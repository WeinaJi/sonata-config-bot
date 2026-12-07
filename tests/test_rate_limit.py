"""The per-user sliding-window rate limiter, with a fake clock."""

import pytest

from rate_limit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


def test_allows_up_to_the_limit_then_blocks(clock):
    limiter = RateLimiter(limit=3, window=60, clock=clock)
    assert [limiter.hit("alice") for _ in range(3)] == [None, None, None]
    assert limiter.hit("alice") == 60  # seconds until the oldest call leaves the window


def test_window_slides(clock):
    limiter = RateLimiter(limit=2, window=60, clock=clock)
    limiter.hit("alice")  # t=0
    clock.now += 30
    limiter.hit("alice")  # t=30
    clock.now += 20
    assert limiter.hit("alice") == pytest.approx(10)  # t=50: the t=0 call expires at t=60
    clock.now += 10
    assert limiter.hit("alice") is None  # t=60: room again


def test_blocked_calls_do_not_count(clock):
    limiter = RateLimiter(limit=1, window=60, clock=clock)
    limiter.hit("alice")
    for _ in range(5):
        assert limiter.hit("alice") is not None
    clock.now += 60
    assert limiter.hit("alice") is None


def test_users_are_limited_separately(clock):
    limiter = RateLimiter(limit=1, window=60, clock=clock)
    assert limiter.hit("alice") is None
    assert limiter.hit("bob") is None
    assert limiter.hit("alice") is not None


def test_zero_disables_the_limit(clock):
    limiter = RateLimiter(limit=0, clock=clock)
    assert all(limiter.hit("alice") is None for _ in range(1000))
