"""
Shared test setup.

No test talks to Gemini, GitHub or your real database:
- DATABASE_URL points at a throwaway SQLite file (set here, before db.py creates its engine)
- the LLM is replaced by stubs or a scripted fake model
- the logged-in user is injected with FastAPI's dependency_overrides
"""

import json
import os
import tempfile
from pathlib import Path

import pytest

# Must run before any app module is imported: db.py builds its engine from DATABASE_URL on import
_TMP_DIR = Path(tempfile.mkdtemp(prefix="sonata-tests-"))
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TMP_DIR / 'test.db'}"
os.environ.setdefault(
    "USER_AGENT", "sonata-config-bot-tests"
)  # silences a langchain_community warning

# The smallest config that passes both Pydantic and libsonata
MINIMAL_CONFIG = {"run": {"tstop": 100.0, "dt": 0.025, "random_seed": 1}}


@pytest.fixture
def minimal_config() -> dict:
    return json.loads(json.dumps(MINIMAL_CONFIG))  # a fresh copy per test


@pytest.fixture
def valid_config_json() -> str:
    return json.dumps(MINIMAL_CONFIG)


@pytest.fixture
def valid_config_reply(valid_config_json) -> str:
    """An assistant reply that presents a valid config the way the prompt asks for."""
    return f"Here is your config:\n```json\n{valid_config_json}\n```"
