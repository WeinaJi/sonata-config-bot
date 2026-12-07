"""
Eval harness: run a scenario against the real LLM several times and report a pass rate.

LLM output varies between runs, so a single pass/fail says little. Each eval runs
EVAL_RUNS times (default 3) and passes if at least EVAL_PASS_THRESHOLD of the runs
pass (default 2/3). A pass-rate table is printed at the end of the session.

    pytest -m llm tests/evals            # needs GOOGLE_API_KEY
    EVAL_RUNS=5 pytest -m llm tests/evals
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

EVAL_RUNS = int(os.environ.get("EVAL_RUNS", "3"))
EVAL_PASS_THRESHOLD = float(os.environ.get("EVAL_PASS_THRESHOLD", "0.66"))


@dataclass
class EvalResult:
    name: str
    runs: int
    passed: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def required(self) -> int:
        return math.ceil(self.runs * EVAL_PASS_THRESHOLD)


_results: list[EvalResult] = []


@pytest.fixture
def evaluate(request) -> Callable[[Callable[[], str | None]], EvalResult]:
    """evaluate(check) runs `check` EVAL_RUNS times and asserts the pass rate.

    `check` returns None on success, or a short reason on failure. An exception
    counts as a failed run, not a crashed test.
    """

    def run(check: Callable[[], str | None]) -> EvalResult:
        result = EvalResult(request.node.name, EVAL_RUNS)
        _results.append(result)
        for i in range(EVAL_RUNS):
            try:
                reason = check()
            except Exception as exc:  # noqa: BLE001 — a broken run is a failed run
                reason = f"{type(exc).__name__}: {exc}"
            if reason is None:
                result.passed += 1
            else:
                result.failures.append(f"run {i + 1}: {reason}")
        assert result.passed >= result.required, (
            f"{result.passed}/{result.runs} runs passed (need {result.required}):\n"
            + "\n".join(result.failures)
        )
        return result

    return run


def pytest_terminal_summary(terminalreporter) -> None:
    if not _results:
        return
    terminalreporter.section("LLM eval pass rates")
    for r in _results:
        status = "PASS" if r.passed >= r.required else "FAIL"
        terminalreporter.write_line(f"{status}  {r.passed}/{r.runs}  {r.name}")
        for failure in r.failures:
            terminalreporter.write_line(f"        {failure[:200]}")
