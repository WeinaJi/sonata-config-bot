"""
rag.py without the network or the real embedding model.

The spec page is a small Sphinx-like HTML fixture and the embeddings are keyword
counts, so which sections a query matches is predictable.
"""

import json

import pytest
from langchain_core.embeddings import Embeddings

import rag

SPEC_HTML = """<!doctype html>
<html><head><title>Simulation Configuration file — Circuit documentation 0.0.52</title></head>
<body>
<nav>Skip to main content Ctrl+K</nav>
<main role="main"><article class="bd-article">
<section id="simulation-configuration-file">
  <h1>Simulation Configuration file<a class="headerlink" href="#">#</a></h1>
  <p>Introduction.</p>
  <section id="run">
    <h2>run<a class="headerlink" href="#run">#</a></h2>
    <p><strong>Mandatory</strong> .</p>
    <table><thead><tr><th><p>Property</p></th><th><p>Type</p></th></tr></thead>
    <tbody><tr><td><p>tstop</p></td><td><p>float</p></td></tr></tbody></table>
    <div class="highlight"><pre>"run": {"tstop": 1000}</pre></div>
  </section>
  <section id="conditions">
    <h2>conditions<a class="headerlink" href="#conditions">#</a></h2>
    <table><thead><tr><th>Property</th><th>Description</th></tr></thead>
    <tbody>
      <tr><td>celsius</td><td>Temperature of experiment.</td></tr>
      <tr><td>mechanisms</td><td><p>GLOBAL variables</p>
        <p>in MOD | files.</p></td></tr>
    </tbody></table>
    <section id="parameters-required-for-modifications">
      <h3>Parameters required for modifications</h3>
      <ul><li>name: descriptive name</li><li>type: ttx or section_list</li></ul>
    </section>
  </section>
</section>
</article></main>
<footer>footer text</footer>
</body></html>
"""

SCHEMA = {
    "title": "SimulationConfig",
    "properties": {"run": {"$ref": "#/$defs/Run"}},
    "$defs": {
        "Run": {"properties": {"tstop": {"type": "number"}}},
        "Conditions": {"properties": {"celsius": {"type": "number"}}},
    },
}

VOCAB = ["run", "tstop", "conditions", "celsius", "modifications", "ttx", "schema"]


class KeywordEmbeddings(Embeddings):
    """One dimension per vocabulary word: the word's count in the text."""

    def _embed(self, text: str) -> list[float]:
        words = text.lower().replace(">", " ").replace(":", " ").split()
        return [float(words.count(w)) + 0.01 for w in VOCAB]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture
def isolated_rag(tmp_path, monkeypatch):
    """rag with its files in tmp_path, a fake fetch, fake embeddings and a fixed schema."""
    fetches = []

    def fake_fetch():
        fetches.append(1)
        return SPEC_HTML, {
            "spec_url": "https://spec.example/page.html",
            "spec_version": rag._spec_version(SPEC_HTML),
            "spec_sha256": rag._sha256(SPEC_HTML),
            "fetched_at": "2026-12-18T00:00:00+00:00",
        }

    monkeypatch.setattr(rag, "SPEC_CACHE", tmp_path / "spec_cache.html")
    monkeypatch.setattr(rag, "SPEC_CACHE_META", tmp_path / "spec_cache.json")
    monkeypatch.setattr(rag, "FAISS_INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(rag, "_fetch_spec", fake_fetch)
    monkeypatch.setattr(rag, "_get_embeddings", KeywordEmbeddings)
    monkeypatch.setattr(rag, "_schema", lambda: json.loads(json.dumps(SCHEMA)))
    monkeypatch.setattr(rag, "_store", None)
    monkeypatch.setattr(rag, "_sections", {})
    monkeypatch.setattr(rag, "_manifest", {})
    rag.fetches = fetches
    return rag


def headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(("## ", "### "))]


# --- parsing -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("html", "version"),
    [
        # all three present: the meta tag wins
        (
            '<title>X documentation 0.0.50</title><meta name="docsearch:version" content="0.0.52"/>'
            '<span class="navbar-version">v0.0.51</span>',
            "v0.0.52",
        ),
        (
            '<title>X documentation 0.0.50</title><span class="navbar-version"> v0.0.51 </span>',
            "v0.0.51",
        ),
        ("<title>Simulation Configuration file — Circuit documentation 0.0.50</title>", "v0.0.50"),
        ("<title>No version</title>", "unknown"),
    ],
)
def test_spec_version_is_read_from_the_page(html, version):
    assert rag._spec_version(f"<html><head>{html}</head></html>") == version


def test_parse_spec_makes_one_section_per_heading_with_paths():
    sections = rag.parse_spec(SPEC_HTML, "https://spec.example/page.html")

    assert list(sections) == [
        "simulation-configuration-file",
        "run",
        "conditions",
        "parameters-required-for-modifications",
    ]
    mods = sections["parameters-required-for-modifications"]
    assert mods.path == "conditions > Parameters required for modifications"
    assert mods.url == "https://spec.example/page.html#parameters-required-for-modifications"
    assert sections["conditions"].children == ["parameters-required-for-modifications"]


def test_parse_spec_keeps_tables_and_code_and_drops_page_chrome():
    sections = rag.parse_spec(SPEC_HTML)
    all_text = "\n".join(s.text for s in sections.values())

    assert "| Property | Description |" in sections["conditions"].text
    # A multi-paragraph cell stays on one row, and a '|' inside it is escaped
    assert "| mechanisms | GLOBAL variables in MOD \\| files. |" in sections["conditions"].text
    assert '```\n"run": {"tstop": 1000}\n```' in sections["run"].text
    assert "Mandatory." in sections["run"].text  # no space before the full stop
    assert "- type: ttx or section_list" in sections["parameters-required-for-modifications"].text
    for junk in ("Ctrl+K", "footer text", "#"):
        assert junk not in all_text.replace("```", "")
    # A section's own text excludes its subsections
    assert "ttx" not in sections["conditions"].text


def test_parse_schema_makes_one_whole_document_per_model():
    sections = rag.parse_schema(SCHEMA)

    assert set(sections) == {"schema:SimulationConfig", "schema:Run", "schema:Conditions"}
    assert json.loads(sections["schema:Conditions"].text) == SCHEMA["$defs"]["Conditions"]
    assert "$defs" not in json.loads(sections["schema:SimulationConfig"].text)


# --- retrieve ----------------------------------------------------------------


def test_retrieve_returns_whole_sections_with_subsections_and_a_version_header(isolated_rag):
    out = isolated_rag.retrieve("conditions celsius", top_k=1)

    assert out.startswith("[SONATA spec v0.0.52, fetched 2026-12-18 from https://spec.example")
    assert headings(out) == [
        "## conditions",
        "### conditions > Parameters required for modifications",
    ]
    assert "Source: https://spec.example/page.html#conditions" in out
    assert "| celsius | Temperature of experiment. |" in out
    assert "- name: descriptive name" in out


def test_a_subsection_already_returned_is_not_repeated_in_its_parent(isolated_rag):
    out = isolated_rag.retrieve("modifications ttx conditions", top_k=4)

    assert out.count("- name: descriptive name") == 1
    assert out.count("| celsius |") == 1


def test_retrieve_returns_each_section_once(isolated_rag):
    out = isolated_rag.retrieve("run tstop", top_k=4)

    found = headings(out)
    assert len(found) == len(set(found))
    assert "## run" in found


def test_retrieve_lists_subsections_that_do_not_fit(isolated_rag, monkeypatch):
    monkeypatch.setattr(isolated_rag, "MAX_SECTION_CHARS", 50)

    out = isolated_rag.retrieve("conditions celsius", top_k=1)

    assert headings(out)[0] == "## conditions"
    assert "- name: descriptive name" not in out
    assert "search for them by name: conditions > Parameters required for modifications" in out


def test_retrieve_respects_the_size_budget_but_always_returns_the_best_match(
    isolated_rag, monkeypatch
):
    monkeypatch.setattr(isolated_rag, "MAX_CONTEXT_CHARS", 10)

    out = isolated_rag.retrieve("conditions celsius")

    assert len([h for h in headings(out) if h.startswith("## ")]) == 1


# --- index lifecycle ---------------------------------------------------------


def test_first_use_fetches_the_spec_then_works_from_the_cache(isolated_rag, monkeypatch):
    isolated_rag.retrieve("run")
    assert isolated_rag.fetches == [1]
    manifest = json.loads((isolated_rag.FAISS_INDEX_DIR / "manifest.json").read_text())
    assert manifest["spec_version"] == "v0.0.52"
    assert manifest["index_format"] == isolated_rag.INDEX_FORMAT

    # A new process: loads the index from disk, no fetch and no rebuild
    monkeypatch.setattr(isolated_rag, "_store", None)
    monkeypatch.setattr(
        isolated_rag, "_build_index", lambda *a: pytest.fail("index should not be rebuilt")
    )
    assert "## run" in isolated_rag.retrieve("run tstop")
    assert isolated_rag.fetches == [1]


@pytest.mark.parametrize(
    "change",
    ["schema", "index_format", "no_manifest", "cached_spec"],
)
def test_out_of_date_index_is_rebuilt_on_load(isolated_rag, monkeypatch, change):
    isolated_rag.retrieve("run")
    monkeypatch.setattr(isolated_rag, "_store", None)
    if change == "schema":
        new = json.loads(json.dumps(SCHEMA))
        new["$defs"]["Run"]["properties"]["dt"] = {"type": "number"}
        monkeypatch.setattr(isolated_rag, "_schema", lambda: new)
    elif change == "index_format":
        monkeypatch.setattr(isolated_rag, "INDEX_FORMAT", isolated_rag.INDEX_FORMAT + 1)
    elif change == "no_manifest":  # e.g. an index built before manifests existed
        (isolated_rag.FAISS_INDEX_DIR / "manifest.json").unlink()
    else:  # a newer spec cached in the image, an older index on a mounted volume
        isolated_rag.SPEC_CACHE.write_text(SPEC_HTML.replace("Introduction", "Intro v2"))
        meta = json.loads(isolated_rag.SPEC_CACHE_META.read_text())
        meta["spec_sha256"] = "new"
        isolated_rag.SPEC_CACHE_META.write_text(json.dumps(meta))

    rebuilds = []
    real_build = isolated_rag._build_index
    monkeypatch.setattr(
        isolated_rag, "_build_index", lambda *a: rebuilds.append(1) or real_build(*a)
    )
    isolated_rag.retrieve("run")

    assert rebuilds == [1]
    assert isolated_rag.fetches == [1]  # rebuilding never needs the network


def test_refresh_rebuilds_only_when_the_live_spec_changed(isolated_rag, monkeypatch):
    assert isolated_rag.refresh() == [
        "spec none -> v0.0.52",
        "index: no manifest (index missing or built by an older version)",
    ]
    assert isolated_rag.refresh() == []

    newer = SPEC_HTML.replace("0.0.52", "0.0.53")
    monkeypatch.setattr(
        isolated_rag,
        "_fetch_spec",
        lambda: (
            newer,
            {
                "spec_url": "https://spec.example/page.html",
                "spec_version": "v0.0.53",
                "spec_sha256": rag._sha256(newer),
                "fetched_at": "2026-12-19T00:00:00+00:00",
            },
        ),
    )
    assert isolated_rag.refresh() == ["spec v0.0.52 -> v0.0.53", "index: spec_sha256 changed"]
    assert isolated_rag.retrieve("run").startswith("[SONATA spec v0.0.53, fetched 2026-12-19")


def test_check_reports_staleness_and_main_returns_exit_codes(isolated_rag, capsys):
    assert isolated_rag.main(["--check"]) == 1
    assert "cached spec none differs from live v0.0.52" in capsys.readouterr().out

    assert isolated_rag.main(["--refresh"]) == 0
    assert isolated_rag.main(["--check"]) == 0
    assert "up to date" in capsys.readouterr().out
