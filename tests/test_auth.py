"""
The GitHub OAuth flow through the real routes and session cookie, with GitHub's
token and user endpoints faked by an httpx.MockTransport.
"""

import itertools
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

import api
import auth

_github_ids = itertools.count(5000)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(auth, "GITHUB_CLIENT_ID", "test-client-id")
    monkeypatch.setattr(auth, "GITHUB_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setattr(auth, "GITHUB_REDIRECT_URI", "")  # derive it from the request
    monkeypatch.setattr(auth, "FRONTEND_URL", "/")
    monkeypatch.setattr(auth, "ALLOWED_GITHUB_USERS", set())
    with TestClient(api.app) as test_client:  # a fresh cookie jar per test
        yield test_client


@pytest.fixture
def github(monkeypatch):
    """Fake GitHub. Set `profile` / `token_response`; `requests` records what the backend sent."""

    class FakeGitHub:
        def __init__(self) -> None:
            self.token_response = {"access_token": "gho_test_token"}
            self.requests: list[httpx.Request] = []
            self.as_user("octocat")

        def as_user(self, login: str) -> None:
            self.profile = {
                "id": next(_github_ids),
                "login": login,
                "name": None,
                "avatar_url": None,
            }

    fake = FakeGitHub()

    def handler(request: httpx.Request) -> httpx.Response:
        fake.requests.append(request)
        if str(request.url) == auth.GITHUB_TOKEN_URL:
            return httpx.Response(200, json=fake.token_response)
        if str(request.url) == auth.GITHUB_USER_URL:
            return httpx.Response(200, json=fake.profile)
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        auth.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    return fake


def start_login(client) -> dict:
    """GET /auth/login; return the query parameters of the GitHub URL it redirects to."""
    response = client.get("/auth/login", follow_redirects=False)
    assert response.status_code == 307
    location = urlparse(response.headers["location"])
    assert f"{location.scheme}://{location.netloc}{location.path}" == auth.GITHUB_AUTHORIZE_URL
    return {key: values[0] for key, values in parse_qs(location.query).items()}


def finish_login(client, state: str, code: str = "one-time-code"):
    """What the browser does when GitHub redirects back."""
    params = {"code": code, "state": state}
    return client.get("/auth/callback", params=params, follow_redirects=False)


# ---------------------------------------------------------------------------
# The happy path
# ---------------------------------------------------------------------------


def test_login_redirects_to_github(client):
    params = start_login(client)
    assert params["client_id"] == "test-client-id"
    assert params["redirect_uri"] == "http://testserver/auth/callback"
    assert params["scope"] == "read:user"
    assert len(params["state"]) >= 32


def test_full_login_flow(client, github):
    response = finish_login(client, start_login(client)["state"])

    assert response.status_code == 307
    assert response.headers["location"] == "/"
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
    assert client.get("/auth/me").json() == {"login": "octocat", "name": None, "avatar_url": None}
    # The backend exchanged the code with the client secret, then fetched the profile
    token_request, user_request = github.requests
    token_form = parse_qs(token_request.content.decode())
    assert token_form["code"] == ["one-time-code"]
    assert token_form["client_secret"] == ["test-client-secret"]
    assert token_form["redirect_uri"] == ["http://testserver/auth/callback"]
    assert user_request.headers["authorization"] == "Bearer gho_test_token"


@pytest.mark.usefixtures("github")
def test_logout(client):
    finish_login(client, start_login(client)["state"])
    assert client.post("/auth/logout").status_code == 204
    assert client.get("/auth/me").status_code == 401


# ---------------------------------------------------------------------------
# State (CSRF protection) and GitHub errors
# ---------------------------------------------------------------------------


def test_callback_rejects_wrong_state(client, github):
    start_login(client)
    assert finish_login(client, "attacker-chosen-state").status_code == 400
    assert github.requests == []  # never got as far as talking to GitHub


def test_callback_without_starting_login(client, github):
    assert finish_login(client, "some-state").status_code == 400
    assert github.requests == []


@pytest.mark.usefixtures("github")
def test_state_can_only_be_used_once(client):
    state = start_login(client)["state"]
    assert finish_login(client, state).status_code == 307
    client.post("/auth/logout")
    assert finish_login(client, state).status_code == 400


def test_user_denied_access_on_github(client, github):
    state = start_login(client)["state"]
    response = client.get("/auth/callback", params={"error": "access_denied", "state": state})
    assert response.status_code == 400
    assert github.requests == []


def test_failed_token_exchange(client, github):
    github.token_response = {"error": "bad_verification_code"}
    assert finish_login(client, start_login(client)["state"]).status_code == 400
    assert client.get("/auth/me").status_code == 401


def test_login_not_configured(client, monkeypatch):
    monkeypatch.setattr(auth, "GITHUB_CLIENT_ID", "")
    assert client.get("/auth/login", follow_redirects=False).status_code == 500


# ---------------------------------------------------------------------------
# ALLOWED_GITHUB_USERS
# ---------------------------------------------------------------------------


def test_allowlisted_user_can_log_in_case_insensitively(client, github, monkeypatch):
    monkeypatch.setattr(auth, "ALLOWED_GITHUB_USERS", {"octocat"})
    github.as_user("OctoCat")
    assert finish_login(client, start_login(client)["state"]).headers["location"] == "/"
    assert client.get("/auth/me").status_code == 200


def test_user_not_on_allowlist_is_refused(client, github, monkeypatch):
    monkeypatch.setattr(auth, "ALLOWED_GITHUB_USERS", {"octocat"})
    github.as_user("mallory")

    response = finish_login(client, start_login(client)["state"])

    assert response.status_code == 307
    assert response.headers["location"] == "/?auth_error=not_allowed"
    assert client.get("/auth/me").status_code == 401


@pytest.mark.usefixtures("github")
def test_removing_a_user_from_the_allowlist_ends_their_session(client, monkeypatch):
    finish_login(client, start_login(client)["state"])
    assert client.get("/auth/me").status_code == 200

    monkeypatch.setattr(auth, "ALLOWED_GITHUB_USERS", {"someone-else"})

    assert client.get("/auth/me").status_code == 401
    assert client.get("/sessions").status_code == 401


# ---------------------------------------------------------------------------
# Demo login (DEMO_PASSWORD)
# ---------------------------------------------------------------------------


@pytest.fixture
def demo(monkeypatch):
    """Demo login enabled with a known password, and a fresh attempt limiter."""
    monkeypatch.setattr(auth, "DEMO_PASSWORD", "let-me-in")
    monkeypatch.setattr(auth, "demo_login_limiter", auth.RateLimiter(limit=5, window=60.0))


def test_login_options_show_which_methods_are_enabled(client, monkeypatch):
    monkeypatch.setattr(auth, "DEMO_PASSWORD", "")
    monkeypatch.setattr(auth, "DEMO_PASSWORD_HINT", "")
    assert client.get("/auth/options").json() == {
        "github": True,
        "demo": False,
        "demo_hint": None,
    }

    monkeypatch.setattr(auth, "DEMO_PASSWORD", "let-me-in")
    monkeypatch.setattr(auth, "GITHUB_CLIENT_SECRET", "")
    assert client.get("/auth/options").json() == {
        "github": False,
        "demo": True,
        "demo_hint": None,
    }


def test_demo_password_hint_is_shown_only_while_demo_login_is_on(client, monkeypatch):
    monkeypatch.setattr(auth, "DEMO_PASSWORD_HINT", "The venue's name")

    monkeypatch.setattr(auth, "DEMO_PASSWORD", "let-me-in")
    assert client.get("/auth/options").json()["demo_hint"] == "The venue's name"

    monkeypatch.setattr(auth, "DEMO_PASSWORD", "")
    assert client.get("/auth/options").json()["demo_hint"] is None


@pytest.mark.usefixtures("demo")
def test_demo_login_with_the_right_password(client):
    response = client.post("/auth/demo", json={"password": "let-me-in"})

    assert response.status_code == 204
    assert client.get("/auth/me").json() == {
        "login": "demo",
        "name": "Demo user",
        "avatar_url": None,
    }
    assert client.get("/sessions").status_code == 200


@pytest.mark.usefixtures("demo")
def test_demo_login_is_one_shared_user(monkeypatch):
    monkeypatch.setattr(api, "opening_message", lambda: "Hello!")  # no LLM call
    with TestClient(api.app) as first, TestClient(api.app) as second:
        for browser in (first, second):
            assert browser.post("/auth/demo", json={"password": "let-me-in"}).status_code == 204

        session_id = first.post("/session").json()["session_id"]

        # A session started in one browser is listed in the other
        assert session_id in [s["session_id"] for s in second.get("/sessions").json()]


@pytest.mark.usefixtures("demo")
def test_demo_login_with_a_wrong_password(client):
    response = client.post("/auth/demo", json={"password": "guess"})

    assert response.status_code == 401
    assert client.get("/auth/me").status_code == 401


def test_demo_login_is_off_without_a_password(client, monkeypatch):
    monkeypatch.setattr(auth, "DEMO_PASSWORD", "")

    assert client.post("/auth/demo", json={"password": ""}).status_code == 404
    assert client.get("/auth/me").status_code == 401


@pytest.mark.usefixtures("demo")
def test_demo_login_attempts_are_rate_limited(client):
    for _ in range(5):
        assert client.post("/auth/demo", json={"password": "guess"}).status_code == 401

    response = client.post("/auth/demo", json={"password": "let-me-in"})

    assert response.status_code == 429
    assert "Retry-After" in response.headers


@pytest.mark.usefixtures("demo")
def test_demo_user_is_not_blocked_by_the_github_allowlist(client, monkeypatch):
    monkeypatch.setattr(auth, "ALLOWED_GITHUB_USERS", {"octocat"})

    client.post("/auth/demo", json={"password": "let-me-in"})

    assert client.get("/auth/me").status_code == 200


@pytest.mark.usefixtures("demo")
def test_turning_demo_login_off_ends_demo_sessions(client, monkeypatch):
    client.post("/auth/demo", json={"password": "let-me-in"})
    assert client.get("/auth/me").status_code == 200

    monkeypatch.setattr(auth, "DEMO_PASSWORD", "")

    assert client.get("/auth/me").status_code == 401
    assert client.get("/sessions").status_code == 401
