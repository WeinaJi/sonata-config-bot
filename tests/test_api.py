"""
Layer 4: the HTTP API with a temporary SQLite database (created by the startup migrations),
the agent functions stubbed out, and the logged-in user injected via dependency_overrides.
"""

import itertools
import json

import pytest
from fastapi.testclient import TestClient

import api
from auth import get_current_user
from data_model import SimulationConfig
from db import upsert_github_user

_github_ids = itertools.count(1000)


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as test_client:  # runs the lifespan: alembic upgrade head
        yield test_client


@pytest.fixture
def make_user(client):
    def make():
        github_id = next(_github_ids)
        # Run on the app's event loop, like the app's own DB calls
        return client.portal.call(upsert_github_user, github_id, f"user{github_id}", None, None)

    return make


@pytest.fixture
def login():
    """login(user) makes every following request act as that user."""

    def as_user(user):
        api.app.dependency_overrides[get_current_user] = lambda: user

    yield as_user
    api.app.dependency_overrides.clear()


@pytest.fixture
def fake_agent(monkeypatch):
    """Replace the three agent entry points that api.py calls; records chat_turn's arguments."""
    calls = {"chat": []}
    replies = {"chat": ("What tstop?", None), "generate": (None, "Not enough information.")}

    def chat_turn(history, message):
        calls["chat"].append((list(history), message))
        return replies["chat"]

    monkeypatch.setattr(api, "opening_message", lambda: "Hello! Let's build a config.")
    monkeypatch.setattr(api, "chat_turn", chat_turn)
    monkeypatch.setattr(api, "extract_config", lambda _history: replies["generate"])
    return calls, replies


@pytest.fixture
def session_id(client, make_user, login, fake_agent):  # noqa: ARG001 — fake_agent: requested for its patches
    login(make_user())
    return client.post("/session").json()["session_id"]


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/session"),
        ("get", "/sessions"),
        ("get", "/session/00000000-0000-0000-0000-000000000000/messages"),
        ("post", "/chat"),
        ("post", "/generate"),
        ("get", "/download/00000000-0000-0000-0000-000000000000"),
        ("get", "/auth/me"),
    ],
)
def test_routes_require_login(client, method, path):
    assert getattr(client, method)(path).status_code == 401


# ---------------------------------------------------------------------------
# Sessions and chat
# ---------------------------------------------------------------------------


def test_new_session_returns_greeting_and_is_listed(client, session_id):
    sessions = client.get("/sessions").json()
    assert [s["session_id"] for s in sessions] == [session_id]
    assert sessions[0]["label"] == "New session"
    assert sessions[0]["has_config"] is False


def test_chat_sends_history_and_stores_messages(client, session_id, fake_agent):
    calls, _ = fake_agent

    response = client.post(
        "/chat", json={"session_id": session_id, "message": "Simulate 100 ms please"}
    )

    assert response.status_code == 200
    assert response.json() == {"reply": "What tstop?", "config": None, "error": None}
    # The agent got the history rebuilt from the DB: synthetic opener + greeting
    history, message = calls["chat"][0]
    assert [m.content for m in history] == [
        "Hello! I'd like to set up a SONATA simulation.",
        "Hello! Let's build a config.",
    ]
    assert message == "Simulate 100 ms please"
    # The synthetic opener is hidden from the UI
    messages = client.get(f"/session/{session_id}/messages").json()
    assert messages == [
        {"role": "assistant", "content": "Hello! Let's build a config."},
        {"role": "user", "content": "Simulate 100 ms please"},
        {"role": "assistant", "content": "What tstop?"},
    ]
    # The first message becomes the session label
    assert client.get("/sessions").json()[0]["label"] == "Simulate 100 ms please"


def test_long_first_message_is_truncated_in_label(client, session_id):
    client.post("/chat", json={"session_id": session_id, "message": "x" * 80})
    assert client.get("/sessions").json()[0]["label"] == "x" * 50 + "…"


def test_config_from_chat_is_saved_and_downloadable(client, session_id, fake_agent, minimal_config):
    _, replies = fake_agent
    replies["chat"] = ("Here it is.", SimulationConfig.model_validate(minimal_config))

    body = client.post("/chat", json={"session_id": session_id, "message": "generate"}).json()

    assert body["config"]["run"] == {
        **body["config"]["run"],
        **minimal_config["run"],
    }  # plus defaults
    assert client.get("/sessions").json()[0]["has_config"] is True
    download = client.get(f"/download/{session_id}")
    assert download.status_code == 200
    assert (
        download.headers["content-disposition"] == 'attachment; filename="simulation_config.json"'
    )
    assert json.loads(download.text) == body["config"]


def test_generate_returns_error_without_saving(client, session_id):
    body = client.post("/generate", json={"session_id": session_id}).json()
    assert body == {"config": None, "error": "Not enough information."}
    assert client.get(f"/download/{session_id}").status_code == 404


def test_generate_saves_config(client, session_id, fake_agent, minimal_config):
    _, replies = fake_agent
    replies["generate"] = (SimulationConfig.model_validate(minimal_config), None)

    body = client.post("/generate", json={"session_id": session_id}).json()

    assert body["error"] is None
    assert body["config"]["run"]["tstop"] == 100.0
    assert client.get(f"/download/{session_id}").status_code == 200


# ---------------------------------------------------------------------------
# Authorization: users only see their own sessions
# ---------------------------------------------------------------------------


def test_other_users_session_is_not_found(client, session_id, make_user, login):
    login(make_user())  # switch to a different user

    assert client.get("/sessions").json() == []
    assert client.get(f"/session/{session_id}/messages").status_code == 404
    assert client.post("/chat", json={"session_id": session_id, "message": "hi"}).status_code == 404
    assert client.post("/generate", json={"session_id": session_id}).status_code == 404
    assert client.get(f"/download/{session_id}").status_code == 404


@pytest.mark.usefixtures("fake_agent")
@pytest.mark.parametrize("bad_id", ["not-a-uuid", "00000000-0000-0000-0000-000000000000"])
def test_unknown_session_is_not_found(client, make_user, login, bad_id):
    login(make_user())
    assert client.get(f"/session/{bad_id}/messages").status_code == 404
    assert client.post("/chat", json={"session_id": bad_id, "message": "hi"}).status_code == 404


# ---------------------------------------------------------------------------
# Rate limiting of the endpoints that call the LLM
# ---------------------------------------------------------------------------


def test_llm_endpoints_are_rate_limited(client, session_id, monkeypatch):
    monkeypatch.setattr(api.llm_rate_limiter, "limit", 3)  # POST /session already used 1

    responses = [
        client.post("/chat", json={"session_id": session_id, "message": "hi"}),
        client.post("/generate", json={"session_id": session_id}),
        client.post("/chat", json={"session_id": session_id, "message": "hi"}),
    ]

    assert [r.status_code for r in responses] == [200, 200, 429]
    assert int(responses[-1].headers["retry-after"]) > 0
    # Endpoints that don't call the LLM are not limited
    assert client.get("/sessions").status_code == 200
    assert client.get(f"/session/{session_id}/messages").status_code == 200
