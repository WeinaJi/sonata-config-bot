# SONATA Config Bot

A conversational AI tool that generates valid [SONATA simulation configuration](https://sonata-extension.readthedocs.io/en/latest/sonata_simulation.html) (BBP extension) JSON files from natural language descriptions.

## What it does

You describe the simulation you want in plain English via a chat interface. The bot asks clarifying questions, then produces a fully validated `simulation_config.json` that conforms to the SONATA specification.

- Guides you through mandatory fields (tstop, dt, random_seed)
- Asks about node_set, conditions, stimuli, reports, and connection overrides
- Validates output against Pydantic models + libsonata
- Self-heals invalid JSON via an LLM fix chain
- Provides a downloadable JSON file
- Persists sessions in PostgreSQL

## Architecture

```
FontEnd (React + Vite)  ──►  FastAPI (api.py)  ──►  LangGraph + Google Gemini (agent.py / chat_chain.py)
                                │                    │                │
                                ▼                    ▼                ▼
                        PostgreSQL (db.py)    RAG context        Pydantic + libsonata
                                             (rag.py + FAISS)   validation (data_model.py)
```

| File | Purpose |
|------|---------|
| `data_model.py` | Pydantic v2 models for the full SONATA simulation config schema |
| `chat_chain.py` | LangChain conversational chain + config extraction + self-healing fix loop |
| `agent.py` | LangGraph ReAct agent with tool calling (alternative to chat_chain.py) |
| `rag.py` | RAG module — embeds SONATA spec + schema into FAISS, retrieves relevant context per query |
| `api.py` | FastAPI server with session management and REST endpoints |
| `auth.py` | GitHub OAuth login, session cookie, and the `get_current_user` dependency |
| `db.py` | SQLAlchemy async models for PostgreSQL session persistence |
| `alembic/` | Alembic migrations for the database schema (`alembic.ini` configures them) |
| `static/index.html` | Browser UI — session sidebar, chat panel, JSON preview + download |

## Quick start

### Prerequisites

- Python 3.11+
- A free [Google AI API key](https://aistudio.google.com/apikey)

### Installation

```bash
pip install -e .
```

For PostgreSQL support (optional):
```bash
pip install -e ".[postgres]"
```

### Setup database

SQLite is used by default — no setup needed. A `sonata_bot.db` file is created automatically.

For PostgreSQL (optional):
```bash
createdb sonata_config_bot
export DATABASE_URL=postgresql+asyncpg://localhost/sonata_config_bot
```

Use a database of its own: Alembic keeps its version in an `alembic_version` table, so
sharing a database with another Alembic project breaks both.

### Database migrations (Alembic)

The schema is managed by [Alembic](https://alembic.sqlalchemy.org/). The server runs
`alembic upgrade head` on startup, so a new database gets its tables automatically.
Migrations live in `alembic/versions/`; they use the same `DATABASE_URL`.

To change the schema:
```bash
# 1. edit the models in db.py, then generate a migration from the diff
alembic revision --autogenerate -m "add users.email"
# 2. read the generated file in alembic/versions/ and fix it if needed
#    (renames show up as drop + add; data backfills must be written by hand)
# 3. apply it (or just restart the server)
alembic upgrade head
```

Other useful commands: `alembic current` (this database's version), `alembic history`,
`alembic downgrade -1` (undo the last migration), `alembic check` (models and database in sync?),
`alembic upgrade head --sql` (print the SQL instead of running it).

A database created before Alembic was added already has the tables: mark it as up to date once
with `alembic stamp head` (in Docker: `docker compose -f docker/docker-compose.yml run --rm app alembic stamp head`).

### Set up GitHub login

The app requires signing in with GitHub (OAuth). Create an OAuth App once at
**GitHub → Settings → Developer settings → OAuth Apps → New OAuth App**:

- **Homepage URL:** `http://localhost:8000`
- **Authorization callback URL:** `http://localhost:8000/auth/callback`

Copy the **Client ID** and generate a **Client secret**. The same app works for both the
dev setup and Docker (cookies are per host, not per port).

| Env var | Required | Meaning |
|---|---|---|
| `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET` | yes | From the OAuth App |
| `SESSION_SECRET` | recommended | Signs the session cookie; without it, logins reset on restart. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `GITHUB_REDIRECT_URI` | dev only | `http://localhost:8000/auth/callback` when using the Vite dev server |
| `FRONTEND_URL` | dev only | Where to land after login: `http://localhost:5173` for the Vite dev server (default `/`) |
| `COOKIE_SECURE` | production | `true` to send the cookie over HTTPS only |
| `ALLOWED_GITHUB_USERS` | production | Comma-separated GitHub usernames allowed to log in (case-insensitive). Empty = any GitHub user, fine locally. Set it in production so strangers can't use up your LLM quota |
| `DEMO_PASSWORD` | optional | Enables a shared demo account for live demos: the login screen shows a password field, and everyone who enters this password is the same `demo` user (same session list, same LLM rate limit). Not restricted by `ALLOWED_GITHUB_USERS`. Empty = no demo login. Use a long password and unset it after the demo |
| `DEMO_PASSWORD_HINT` | optional | Hint shown under the demo password field, e.g. a question only your audience can answer. Public: anyone opening the login page can read it. Shown only while `DEMO_PASSWORD` is set |
| `LLM_REQUESTS_PER_MINUTE` | optional | Per-user limit on the endpoints that call the LLM (new session, chat, generate); default 20, `0` = no limit. Kept in memory per server process |

Sessions are private: each user only sees and opens their own. Sessions created before
login existed have no owner and are no longer listed.

### Run

```bash
export GOOGLE_API_KEY=<your_key>
export GITHUB_CLIENT_ID=<id> GITHUB_CLIENT_SECRET=<secret> SESSION_SECRET=<random>
export GITHUB_REDIRECT_URI=http://localhost:8000/auth/callback FRONTEND_URL=http://localhost:5173
# start back end
uvicorn api:app --reload --host 0.0.0.0 --port 8000

# in a second terminal: start front end
cd frontend
npm install   # first time only
npm run dev
```

Open http://localhost:5173 in your browser (Vite proxies API calls to the backend on port 8000).

### Run with Docker

Runs the backend (serving the built frontend) and PostgreSQL:

```bash
export GOOGLE_API_KEY=<your_key>   # or put these in docker/.env
export GITHUB_CLIENT_ID=<id> GITHUB_CLIENT_SECRET=<secret> SESSION_SECRET=<random>
docker compose -f docker/docker-compose.yml up --build
docker exec -it <postgres_container_id> psql -U sonata -d sonata_config_bot # check the db
```

Open http://localhost:8000. Sessions and the RAG index are kept in Docker volumes; `docker compose -f docker/docker-compose.yml down -v` wipes them.

### CLI mode

```bash
export GOOGLE_API_KEY=<your_key>
python chat_chain.py
```

### MCP server

`mcp_server.py` exposes the agent's tools (spec search, validation, valid input modules,
report types and override fields) to any MCP client, which brings its own LLM. It runs over
stdio, so it is local only: the client starts it as a subprocess. No `GOOGLE_API_KEY` needed.

```bash
# Claude Code (use absolute paths)
claude mcp add sonata -- /path/to/python /path/to/sonata-config-bot/mcp_server.py
```

For Claude Desktop, add the same command under `mcpServers` in `claude_desktop_config.json`.

To try the tools without an LLM client, open them in the
[MCP Inspector](https://github.com/modelcontextprotocol/inspector) (needs Node.js). It opens
a web UI where you can list the tools and call them by hand:

```bash
# Use the Python of the environment where the project is installed
npx @modelcontextprotocol/inspector /path/to/python mcp_server.py
```

### Using the chain (alternative)

In `api.py`, switch the imports:

```python
from chat_chain import chat_turn, extract_config, opening_message
```

The chain mode uses a simpler approach with a self-healing fix loop instead of tool calling.

### Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no API keys and never call Gemini or GitHub; they use a temporary SQLite
database, so they don't touch the one in `DATABASE_URL`.

| File | What it tests |
|------|---------------|
| `tests/test_agent_tools.py` | The agent's tools (`validate_config`, lookups) and JSON extraction |
| `tests/test_agent_turn.py` | `agent_chat_turn` / `agent_extract_config` / `agent_opening_message`, with the agent stubbed |
| `tests/test_agent_graph.py` | The real ReAct graph and tools, driven by a scripted fake LLM |
| `tests/test_api.py` | The HTTP endpoints, including login and per-user access, with the agent stubbed |

#### Evals (real LLM)

`tests/evals/` runs the real agent against Gemini on fixed scenarios: a full conversation
ends in a valid config, `validate_config` is called at most twice, list questions use the
lookup tools, an invalid report type gets corrected, and each message asks about one topic
(scored by an LLM judge). LLM output varies, so each scenario runs `EVAL_RUNS` times
(default 3) and passes at a pass rate of `EVAL_PASS_THRESHOLD` (default 0.66).

They are skipped by plain `pytest`; run them after changing the prompt or `LLM_MODEL`:

```bash
pytest -m llm tests/evals          # or: tox -e evals   (needs GOOGLE_API_KEY, uses API quota)
EVAL_RUNS=5 pytest -m llm tests/evals
```

## Features

### Agent mode (`agent.py`) — default
- LangGraph ReAct agent with local lookup tools: `validate_config`, `retrieve_spec`, `get_input_modules`, `get_report_types`, and `get_connection_override_fields`
- `get_input_modules` and `get_report_types` inspect the local libsonata parser bindings; `get_connection_override_fields` inspects the local Pydantic schema
- Lookup tools do not directly call an LLM or embedding service, although using one through the agent may require an additional Gemini turn
- LLM decides autonomously when to retrieve information, validate, and fix errors
- Requires a model with reliable tool calling (Google Gemini recommended)

### Chain mode (`chat_chain.py`) — alternative
- Conversational chain with system prompt + JSON schema injection
- RAG context retrieval per turn (SONATA spec + Pydantic schema)
- Self-healing: if generated JSON fails validation, sends the error back to the LLM for automatic fix (up to 2 retries)

### RAG (`rag.py`)
- Splits the SONATA spec page into its sections (one per heading, tables kept as Markdown) and the Pydantic JSON schema into one document per model
- Embeds small chunks locally with FastEmbed (`BAAI/bge-small-en-v1.5`, no API key or rate limits) and stores them in FAISS (`faiss_index/<model>/`)
- `retrieve(query)` returns the **whole sections** the best chunks belong to (with their subsections when they fit), under a header naming the spec version, e.g. `[SONATA spec v0.0.52, fetched 2026-12-18 from ...]`
- First run fetches the spec (cached in `spec_cache.html`), downloads the model (~65 MB) and builds the index in a few seconds; later runs load from disk with no network calls
- `faiss_index/<model>/manifest.json` records what the index was built from (spec version and hash, schema hash, model, index format); the index is rebuilt automatically when any of these change, e.g. after editing `data_model.py`
- Refresh the spec from the web explicitly:

  ```bash
  python -m rag --refresh   # re-fetch the spec, rebuild the index if anything changed
  python -m rag --check     # exit 1 if the cached spec or the index is out of date (for CI)
  ```

- Docker builds fetch the spec at build time; force a fresh fetch with `--build-arg SPEC_REFRESH=$(date +%F)`, and set `SPEC_URL` to use another docs version

### Session persistence (`db.py`)
- SQLite by default (zero setup, just a file)
- PostgreSQL supported via `DATABASE_URL` env var
- Sessions and messages survive server restarts
- Sessions listed in the UI sidebar with labels and timestamps

## Spec coverage

The Pydantic models cover the full SONATA simulation config specification (v2.4):

- `run` — all mandatory and optional fields
- `output` — output directory, spikes file, sort order
- `conditions` — temperature, v_init, mechanisms, modifications
- `inputs` — all 15 stimulus modules (linear, pulse, noise, shot_noise, ornstein_uhlenbeck, etc.)
- `reports` — compartment, summation, synapse, LFP, compartment_set
- `connection_overrides` — synaptic weight and property adjustments

## TODO

- [ ] Improve agent reliability (tool-calling format issues with some models)
- [ ] Add user authentication for multi-user deployment
- [ ] Add session expiry / cleanup
- [ ] Improve CLI Mode

## License

TBD
