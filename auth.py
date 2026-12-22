"""
GitHub OAuth login (Authorization Code flow) with a signed session cookie.

  GET  /auth/login     Redirect the browser to GitHub's consent page
  GET  /auth/callback  GitHub redirects back here with ?code=...&state=...
  GET  /auth/me        The logged-in user, or 401
  POST /auth/logout    Clear the session cookie
  POST /auth/demo      Log in as the shared demo user with DEMO_PASSWORD (if set)
  GET  /auth/options   Which login methods are enabled, for the login screen

Flow:
  1. /auth/login stores a random `state` in the session cookie and redirects to GitHub.
  2. The user approves; GitHub redirects to /auth/callback with a one-time `code`.
  3. We check `state` (CSRF protection), exchange `code` + client secret for an access
     token server-side, and fetch the GitHub profile with it.
  4. If ALLOWED_GITHUB_USERS is set and the user isn't in it, we stop here and send the
     browser back to the UI with ?auth_error=not_allowed.
  5. We upsert the user and store only our own `user_id` in the cookie. The GitHub token
     is not kept — we only need it once, to learn who the user is.

Demo login: when DEMO_PASSWORD is set, POST /auth/demo with that password logs the
browser in as one shared demo user, so a live demo needs no GitHub account. The demo user
is exempt from ALLOWED_GITHUB_USERS; unsetting DEMO_PASSWORD locks it out again, cookies
included. Wrong passwords are rate-limited per client IP.

Other routes require a user by declaring a `user: CurrentUser` parameter. The allowlist is
checked there too, so removing someone from it locks them out without waiting for their
cookie to expire.
"""

from __future__ import annotations

import logging
import secrets
from typing import Annotated
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel

from config import (
    ALLOWED_GITHUB_USERS,
    DEMO_PASSWORD,
    DEMO_PASSWORD_HINT,
    FRONTEND_URL,
    GITHUB_CLIENT_ID,
    GITHUB_CLIENT_SECRET,
    GITHUB_REDIRECT_URI,
)
from db import User, get_user, upsert_github_user
from rate_limit import RateLimiter

logger = logging.getLogger(__name__)

GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"  # noqa: S105 — a URL, not a secret
GITHUB_USER_URL = "https://api.github.com/user"
GITHUB_SCOPE = "read:user"  # public profile only

# The shared demo user is stored like a GitHub user with this id: GitHub ids are positive,
# so it can never collide with a real account (and needs no schema change)
DEMO_GITHUB_ID = -1
DEMO_LOGIN = "demo"
# Demo login attempts per client IP per minute, so the password can't be brute-forced
demo_login_limiter = RateLimiter(limit=5, window=60.0)

router = APIRouter(prefix="/auth", tags=["auth"])


class DemoLogin(BaseModel):
    password: str


class LoginOptions(BaseModel):
    github: bool
    demo: bool
    demo_hint: str | None = None  # shown under the demo password field


class UserInfo(BaseModel):
    login: str
    name: str | None = None
    avatar_url: str | None = None


# ---------------------------------------------------------------------------
# Dependency
# ---------------------------------------------------------------------------


def is_allowed(login: str) -> bool:
    """Whether this GitHub user may use the app (everyone, if no allowlist is set)."""
    return not ALLOWED_GITHUB_USERS or login.lower() in ALLOWED_GITHUB_USERS


def _may_use_app(user: User) -> bool:
    if user.github_id == DEMO_GITHUB_ID:
        return bool(DEMO_PASSWORD)  # the demo account exists only while demo login is on
    return is_allowed(user.login)


async def get_current_user(request: Request) -> User:
    """Return the logged-in user, or raise 401. Routes use it through `CurrentUser`."""
    user_id = request.session.get("user_id")
    user = await get_user(user_id) if user_id else None
    if user is None or not _may_use_app(user):
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return user


# Use in route signatures: `user: CurrentUser`
CurrentUser = Annotated[User, Depends(get_current_user)]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


def _redirect_uri(request: Request) -> str:
    return GITHUB_REDIRECT_URI or str(request.url_for("auth_callback"))


@router.get("/login")
async def login(request: Request):
    """Start the OAuth flow by redirecting to GitHub."""
    if not GITHUB_CLIENT_ID or not GITHUB_CLIENT_SECRET:
        raise HTTPException(
            status_code=500,
            detail="GitHub login is not configured. Set GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET.",
        )
    state = secrets.token_urlsafe(32)
    request.session["oauth_state"] = state
    params = {
        "client_id": GITHUB_CLIENT_ID,
        "redirect_uri": _redirect_uri(request),
        "scope": GITHUB_SCOPE,
        "state": state,
        "allow_signup": "true",
    }
    return RedirectResponse(f"{GITHUB_AUTHORIZE_URL}?{urlencode(params)}")


@router.get("/callback", name="auth_callback")
async def callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    """GitHub redirects here after the user approves (or denies) access."""
    expected_state = request.session.pop("oauth_state", None)
    if error:
        raise HTTPException(status_code=400, detail=f"GitHub login failed: {error}")
    if (
        not code
        or not state
        or not expected_state
        or not secrets.compare_digest(state, expected_state)
    ):
        raise HTTPException(
            status_code=400, detail="Invalid OAuth state. Please try logging in again."
        )

    async with httpx.AsyncClient(timeout=10) as client:
        token_response = await client.post(
            GITHUB_TOKEN_URL,
            data={
                "client_id": GITHUB_CLIENT_ID,
                "client_secret": GITHUB_CLIENT_SECRET,
                "code": code,
                "redirect_uri": _redirect_uri(request),
            },
            headers={"Accept": "application/json"},
        )
        access_token = token_response.json().get("access_token")
        if not access_token:
            logger.warning("GitHub token exchange failed: %s", token_response.text[:200])
            raise HTTPException(status_code=400, detail="GitHub did not return an access token.")

        user_response = await client.get(
            GITHUB_USER_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github+json",
            },
        )
        if user_response.status_code != 200:
            raise HTTPException(status_code=502, detail="Could not fetch the GitHub profile.")
        profile = user_response.json()

    if not is_allowed(profile["login"]):
        logger.warning("GitHub login refused, not in ALLOWED_GITHUB_USERS: %s", profile["login"])
        request.session.clear()
        return RedirectResponse(f"{FRONTEND_URL}?{urlencode({'auth_error': 'not_allowed'})}")

    user = await upsert_github_user(
        github_id=profile["id"],
        login=profile["login"],
        name=profile.get("name"),
        avatar_url=profile.get("avatar_url"),
    )
    logger.info("GitHub login: %s", user.login)

    # Start a fresh session so nothing from before login carries over (session fixation)
    request.session.clear()
    request.session["user_id"] = user.id
    return RedirectResponse(FRONTEND_URL)


@router.get("/options", response_model=LoginOptions)
async def options():
    """Which login methods are enabled, so the login screen can show only those."""
    return LoginOptions(
        github=bool(GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET),
        demo=bool(DEMO_PASSWORD),
        # Only while demo login is on, so a leftover hint doesn't hint at a disabled login
        demo_hint=(DEMO_PASSWORD_HINT or None) if DEMO_PASSWORD else None,
    )


@router.post("/demo", status_code=204)
async def demo_login(request: Request, body: DemoLogin):
    """Log in as the shared demo user with DEMO_PASSWORD."""
    if not DEMO_PASSWORD:
        raise HTTPException(status_code=404, detail="Demo login is not enabled.")
    client_ip = request.client.host if request.client else "unknown"
    if (retry_after := demo_login_limiter.hit(client_ip)) is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many login attempts. Please wait a minute.",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
    if not secrets.compare_digest(body.password.encode(), DEMO_PASSWORD.encode()):
        logger.warning("Demo login refused: wrong password from %s", client_ip)
        raise HTTPException(status_code=401, detail="Wrong demo password.")

    user = await upsert_github_user(
        github_id=DEMO_GITHUB_ID, login=DEMO_LOGIN, name="Demo user", avatar_url=None
    )
    logger.info("Demo login from %s", client_ip)
    request.session.clear()  # fresh session, as after GitHub login
    request.session["user_id"] = user.id
    return Response(status_code=204)


@router.get("/me", response_model=UserInfo)
async def me(request: Request):
    """Return the logged-in user, or 401 if not logged in."""
    user = await get_current_user(request)
    return UserInfo(login=user.login, name=user.name, avatar_url=user.avatar_url)


@router.post("/logout", status_code=204)
async def logout(request: Request):
    """Log out by clearing the session cookie."""
    request.session.clear()
    return Response(status_code=204)
