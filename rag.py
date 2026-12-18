"""
RAG module — Retrieval-Augmented Generation for SONATA spec context.

Splits the SONATA simulation config spec into its sections (one per heading) and
the Pydantic JSON schema into one document per model. Small chunks of each are
embedded locally with FastEmbed (ONNX, no API calls) and stored in FAISS, but
`retrieve(query)` returns the whole section each matching chunk came from, so the
caller never sees half a table.

A manifest next to the index records what it was built from (spec version and
hash, schema hash, embedding model, index format). The index is rebuilt
automatically when any of those no longer match. Fetching a newer spec from the
web only happens on an explicit refresh:

    python -m rag --refresh   # re-fetch the spec, rebuild if anything changed
    python -m rag --check     # exit 1 if the index or the cached spec is out of date
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SPEC_URL = os.environ.get(
    "SPEC_URL", "https://sonata-extension.readthedocs.io/en/latest/sonata_simulation.html"
)
# Raw HTML, so the headings and tables survive; the metadata records version and fetch time
SPEC_CACHE = Path(__file__).parent / "spec_cache.html"
SPEC_CACHE_META = Path(__file__).parent / "spec_cache.json"
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# One index per embedding model — vectors from different models are not compatible
FAISS_INDEX_DIR = Path(__file__).parent / "faiss_index" / EMBEDDING_MODEL.replace("/", "__")
MANIFEST_FILE = "manifest.json"
SECTIONS_FILE = "sections.json"
# Bump when the way documents are split or rendered changes: existing indexes get rebuilt
INDEX_FORMAT = 2
CHUNK_SIZE = 800  # size of the embedded chunks, not of what retrieve() returns
CHUNK_OVERLAP = 100
TOP_K = 4  # max number of sections returned per query
# Total size of what retrieve() returns. The best match is always returned whole,
# further sections only while they fit.
MAX_CONTEXT_CHARS = 10_000
# A section is returned together with its subsections when all of it fits in this size
# (e.g. "conditions" + "parameters required for modifications"); otherwise only the
# subsection titles are listed.
MAX_SECTION_CHARS = 8_000
# Chunks embedded at once. Memory grows with batch size: building the index peaked at
# ~2.4 GB with FastEmbed's default of 256 and ~430 MB with 4 (same vectors, and faster),
# which matters on small instances such as Render's 512 MB free tier.
EMBED_BATCH_SIZE = 4
FETCH_TIMEOUT_S = 30

# ---------------------------------------------------------------------------
# Module-level state (lazy init)
# ---------------------------------------------------------------------------

_store: FAISS | None = None
_sections: dict[str, Section] = {}
_manifest: dict = {}
_embeddings: FastEmbedEmbeddings | None = None
# Requests call retrieve() from worker threads: build each object only once.
# Re-entrant because _get_store() calls _get_embeddings().
_init_lock = threading.RLock()


@dataclass
class Section:
    id: str
    path: str  # heading path, e.g. "conditions > Parameters required for modifications"
    text: str  # rendered content of this section only, without its subsections
    url: str
    children: list[str]

    def to_json(self) -> dict:
        return self.__dict__


def _get_embeddings() -> FastEmbedEmbeddings:
    global _embeddings  # noqa: PLW0603
    with _init_lock:
        if _embeddings is None:
            logger.info(
                "Loading local embedding model: %s from %s",
                EMBEDDING_MODEL,
                os.environ.get("FASTEMBED_CACHE_DIR"),
            )
            # cache_dir=None uses FastEmbed's default;
            # set FASTEMBED_CACHE_DIR to keep the model somewhere persistent
            _embeddings = FastEmbedEmbeddings(
                model_name=EMBEDDING_MODEL,
                cache_dir=os.environ.get("FASTEMBED_CACHE_DIR"),
                batch_size=EMBED_BATCH_SIZE,
            )
    return _embeddings


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Spec: fetch and cache
# ---------------------------------------------------------------------------


def _spec_version(html: str) -> str:
    """
    Docs version as the page states it, e.g. 'v0.0.52'.

    Tried in order: the <meta name="docsearch:version"> tag Sphinx writes for search tools
    ('0.0.52'), the navbar version badge ('v0.0.52'), and the end of the page title
    ('... Circuit documentation 0.0.52').
    """
    soup = BeautifulSoup(html, "html.parser")
    meta = soup.find("meta", attrs={"name": "docsearch:version"})
    badge = soup.select_one(".navbar-version")
    candidates = [
        meta.get("content", "") if meta else "",
        badge.get_text(strip=True) if badge else "",
        soup.title.get_text(strip=True) if soup.title else "",
    ]
    for text in candidates:
        if match := re.search(r"\bv?(\d+\.\d+(?:\.\d+)?)\s*$", text):
            return f"v{match.group(1)}"
    return "unknown"


def _fetch_spec() -> tuple[str, dict]:
    import httpx

    logger.info("Fetching spec from: %s", SPEC_URL)
    response = httpx.get(SPEC_URL, timeout=FETCH_TIMEOUT_S, follow_redirects=True)
    response.raise_for_status()
    html = response.text
    meta = {
        "spec_url": SPEC_URL,
        "spec_version": _spec_version(html),
        "spec_sha256": _sha256(html),
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return html, meta


def _write_cache(html: str, meta: dict) -> None:
    SPEC_CACHE.write_text(html, encoding="utf-8")
    SPEC_CACHE_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Spec %s cached to: %s", meta["spec_version"], SPEC_CACHE)


def _read_cache() -> tuple[str, dict] | None:
    if not (SPEC_CACHE.exists() and SPEC_CACHE_META.exists()):
        return None
    return SPEC_CACHE.read_text(encoding="utf-8"), json.loads(SPEC_CACHE_META.read_text())


def _load_spec() -> tuple[str, dict]:
    """The cached spec (works offline), fetched and cached on first use."""
    cached = _read_cache()
    if cached is not None:
        logger.info("Loading spec from local cache: %s", SPEC_CACHE)
        return cached
    html, meta = _fetch_spec()
    _write_cache(html, meta)
    return html, meta


# ---------------------------------------------------------------------------
# Spec: split into sections
# ---------------------------------------------------------------------------

_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")


def _heading(section: Tag) -> str:
    h = section.find(_HEADINGS)
    if h is None:
        return section.get("id", "")
    for link in h.select("a.headerlink"):  # the '#' permalink after each heading
        link.decompose()
    return h.get_text(" ", strip=True)


def _text(el: Tag) -> str:
    """Text on one line: inline tags joined by spaces, but no space before punctuation."""
    text = " ".join(el.get_text(" ").split())
    return re.sub(r" ([.,;:!?)])", r"\1", text)


def _render_table(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [_text(c).replace("|", "\\|") for c in tr.find_all(["th", "td"])]
        rows.append("| " + " | ".join(cells) + " |")
        if tr.find("th") and len(rows) == 1:
            rows.append("|" + " --- |" * len(cells))
    return "\n".join(rows)


# Skipped: nested sections are rendered as sections of their own, and the section's
# heading path is prepended separately
_SKIPPED = ("section", "script", "style", *_HEADINGS)


def _render_block(el: Tag) -> list[str]:
    if el.name == "table":
        return [_render_table(el)]
    if el.name == "pre":
        return ["```\n" + el.get_text().rstrip() + "\n```"]
    if el.name in ("ul", "ol"):
        return ["\n".join("- " + _text(li) for li in el.find_all("li", recursive=False))]
    if el.name in ("p", "dt", "dd", "caption"):
        return [text] if (text := _text(el)) else []
    return _render(el)  # div, blockquote, dl, ...: containers


def _render(el: Tag) -> list[str]:
    """Text blocks of an element, skipping nested sections and headings."""
    blocks: list[str] = []
    for child in el.children:
        if isinstance(child, NavigableString):
            if text := child.strip():
                blocks.append(text)
        elif isinstance(child, Tag) and child.name not in _SKIPPED:
            blocks.extend(_render_block(child))
    return blocks


def parse_spec(html: str, url: str = SPEC_URL) -> dict[str, Section]:
    """One Section per <section> of the Sphinx page, keyed by its HTML id, in page order."""
    soup = BeautifulSoup(html, "html.parser")
    main = soup.select_one("article.bd-article") or soup.select_one("[role=main]") or soup
    sections: dict[str, Section] = {}
    for sec in main.find_all("section"):
        sec_id = sec.get("id")
        if not sec_id:
            continue
        ancestors = [_heading(p) for p in reversed(sec.find_parents("section"))]
        # The page title (h1) is the same for every section; leave it out of the path
        path = " > ".join([*ancestors[1:], _heading(sec)])
        children = [c["id"] for c in sec.find_all("section", recursive=False) if c.get("id")]
        sections[sec_id] = Section(
            id=sec_id,
            path=path,
            text="\n\n".join(_render(sec)),
            url=f"{url}#{sec_id}",
            children=children,
        )
    return sections


# ---------------------------------------------------------------------------
# Schema: one document per Pydantic model
# ---------------------------------------------------------------------------


def _schema() -> dict:
    from data_model import SimulationConfig

    return SimulationConfig.model_json_schema(mode="serialization")


def parse_schema(schema: dict) -> dict[str, Section]:
    """One Section per model in the JSON schema, plus the top-level SimulationConfig."""
    top = {k: v for k, v in schema.items() if k != "$defs"}
    models = {schema.get("title", "SimulationConfig"): top, **schema.get("$defs", {})}
    return {
        f"schema:{name}": Section(
            id=f"schema:{name}",
            path=f"JSON schema: {name}",
            text=json.dumps(definition, indent=1),
            url="data_model.py",
            children=[],
        )
        for name, definition in models.items()
    }


# ---------------------------------------------------------------------------
# Index: build, load, check
# ---------------------------------------------------------------------------


def _expected_manifest(spec_meta: dict, schema: dict) -> dict:
    return {
        **spec_meta,
        "schema_sha256": _sha256(json.dumps(schema, sort_keys=True)),
        "embedding_model": EMBEDDING_MODEL,
        "index_format": INDEX_FORMAT,
    }


_COMPARED_KEYS = ("spec_sha256", "schema_sha256", "embedding_model", "index_format")


def _stale_reasons(manifest: dict | None, expected: dict) -> list[str]:
    if manifest is None:
        return ["no manifest (index missing or built by an older version)"]
    return [f"{key} changed" for key in _COMPARED_KEYS if manifest.get(key) != expected.get(key)]


def _read_manifest(index_dir: Path) -> dict | None:
    files = (index_dir / "index.faiss", index_dir / MANIFEST_FILE, index_dir / SECTIONS_FILE)
    # check the files, not the dir — a mounted volume creates an empty dir
    if not all(f.exists() for f in files):
        return None
    return json.loads((index_dir / MANIFEST_FILE).read_text())


def _chunks(sections: dict[str, Section]) -> list[Document]:
    """Small chunks to embed, each tagged with the section it belongs to."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    # The heading path in every chunk helps queries like "conditions keys" match
    return [
        Document(page_content=f"{sec.path}\n{chunk}", metadata={"section_id": sec.id})
        for sec in sections.values()
        for chunk in splitter.split_text(sec.text)
    ]


def _build_index(html: str, expected: dict, schema: dict) -> tuple[FAISS, dict[str, Section]]:
    sections = {**parse_spec(html, expected["spec_url"]), **parse_schema(schema)}
    chunks = _chunks(sections)
    logger.info("Built %d chunks from %d sections", len(chunks), len(sections))

    store = FAISS.from_documents(chunks, _get_embeddings())
    manifest = {**expected, "built_at": datetime.now(UTC).isoformat(timespec="seconds")}

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(FAISS_INDEX_DIR))
    (FAISS_INDEX_DIR / SECTIONS_FILE).write_text(
        json.dumps({k: s.to_json() for k, s in sections.items()}), encoding="utf-8"
    )
    # Written last: an index without a manifest counts as missing and is rebuilt
    (FAISS_INDEX_DIR / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
    logger.info("FAISS index (%s) saved to: %s", manifest["spec_version"], FAISS_INDEX_DIR)
    return store, sections


def _load_index() -> tuple[FAISS, dict[str, Section]]:
    store = FAISS.load_local(
        str(FAISS_INDEX_DIR), _get_embeddings(), allow_dangerous_deserialization=True
    )
    raw = json.loads((FAISS_INDEX_DIR / SECTIONS_FILE).read_text(encoding="utf-8"))
    return store, {k: Section(**v) for k, v in raw.items()}


def _get_store() -> FAISS:
    global _store, _sections, _manifest  # noqa: PLW0603
    with _init_lock:
        if _store is None:
            html, spec_meta = _load_spec()
            schema = _schema()
            expected = _expected_manifest(spec_meta, schema)
            manifest = _read_manifest(FAISS_INDEX_DIR)
            if reasons := _stale_reasons(manifest, expected):
                logger.info("Rebuilding FAISS index at %s: %s", FAISS_INDEX_DIR, "; ".join(reasons))
                _store, _sections = _build_index(html, expected, schema)
                manifest = _read_manifest(FAISS_INDEX_DIR)
            else:
                logger.info("Loading FAISS index from disk: %s", FAISS_INDEX_DIR)
                _store, _sections = _load_index()
            _manifest = manifest or {}
    return _store


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _section_text(sec: Section, shown: set[str]) -> tuple[str, set[str]]:
    """
    A section with its subsections when they fit, otherwise with their titles listed.

    Subsections already in `shown` are left out. Returns the text and the ids it covers.
    """
    descendants: list[Section] = []
    stack = list(reversed(sec.children))
    while stack:
        child = _sections[stack.pop()]
        if child.id not in shown:
            descendants.append(child)
            stack.extend(reversed(child.children))

    head = f"## {sec.path}\nSource: {sec.url}\n\n{sec.text}"
    full = [head] + [f"### {d.path}\n\n{d.text}" for d in descendants]
    if sum(map(len, full)) <= MAX_SECTION_CHARS:
        return "\n\n".join(full), {sec.id} | {d.id for d in descendants}
    if not sec.children:
        return head, {sec.id}
    titles = ", ".join(_sections[c].path for c in sec.children)
    return f"{head}\n\n(Subsections, search for them by name: {titles})", {sec.id}


def spec_info() -> dict:
    """What the index was built from: spec version, URL, fetch and build times."""
    _get_store()
    return dict(_manifest)


def retrieve(query: str, top_k: int = TOP_K) -> str:
    """
    Retrieve the spec sections most relevant to a query.

    Returns one string, ready to inject into an LLM prompt: a header naming the
    spec version, then each matching section in full.
    """
    logger.info("retrieve called")
    store = _get_store()
    hits = store.similarity_search(query, k=top_k * 4)  # several chunks often share a section

    shown: set[str] = set()  # sections already in the result, including subsections
    blocks: list[str] = []
    size = 0
    for hit in hits:
        sec_id = hit.metadata["section_id"]
        if sec_id in shown:
            continue
        text, covered = _section_text(_sections[sec_id], shown)
        if blocks and size + len(text) > MAX_CONTEXT_CHARS:
            continue  # a smaller section further down may still fit
        blocks.append(text)
        size += len(text)
        shown |= covered
        if len(blocks) == top_k:
            break

    header = (
        f"[SONATA spec {_manifest.get('spec_version', 'unknown')}, "
        f"fetched {str(_manifest.get('fetched_at', 'unknown'))[:10]} from "
        f"{_manifest.get('spec_url', SPEC_URL)}]"
    )
    return header + "\n\n" + "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------------------
# CLI: python -m rag --refresh | --check
# ---------------------------------------------------------------------------


def refresh() -> list[str]:
    """Fetch the spec again and rebuild the index if anything changed. Returns what changed."""
    global _store  # noqa: PLW0603
    html, meta = _fetch_spec()
    cached = _read_cache()
    old_meta = cached[1] if cached else {}
    changes = []
    if old_meta.get("spec_sha256") != meta["spec_sha256"]:
        changes.append(
            f"spec {old_meta.get('spec_version', 'none')} -> {meta['spec_version']}"
            + ("" if old_meta.get("spec_version") != meta["spec_version"] else " (content changed)")
        )
        _write_cache(html, meta)
    else:
        meta = old_meta  # keep the original fetch time of unchanged content

    schema = _schema()
    expected = _expected_manifest(meta, schema)
    if reasons := _stale_reasons(_read_manifest(FAISS_INDEX_DIR), expected):
        changes.extend(f"index: {r}" for r in reasons)
        with _init_lock:
            _store = None
            _build_index(html, expected, schema)
    return changes


def check() -> list[str]:
    """Reasons the index is out of date, compared with the live spec and current schema."""
    _, live = _fetch_spec()
    reasons = []
    cached = _read_cache()
    if cached is None or cached[1]["spec_sha256"] != live["spec_sha256"]:
        cached_version = cached[1]["spec_version"] if cached else "none"
        reasons.append(f"cached spec {cached_version} differs from live {live['spec_version']}")
    expected = _expected_manifest(live, _schema())
    reasons += [f"index: {r}" for r in _stale_reasons(_read_manifest(FAISS_INDEX_DIR), expected)]
    return reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag", description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--refresh", action="store_true", help="re-fetch the spec, rebuild if needed"
    )
    group.add_argument("--check", action="store_true", help="exit 1 if anything is out of date")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.refresh:
        changes = refresh()
        print("\n".join(changes) if changes else "Spec and index are up to date.")
        print(f"Index: {json.loads((FAISS_INDEX_DIR / MANIFEST_FILE).read_text())}")
        return 0
    reasons = check()
    print("\n".join(reasons) if reasons else "Spec and index are up to date.")
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
