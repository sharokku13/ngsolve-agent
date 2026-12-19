"""Tests for the D3 child-process runner and for the way run_d3_agent calls it."""

import json
import os
import sys
from pathlib import Path

from ngsolve_agent import d3_agent
from ngsolve_agent.schemas import PoissonTask

_ENV_KEYS = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE")


def _env() -> dict[str, str]:
    return {key: os.environ[key] for key in _ENV_KEYS if key in os.environ}


def _run(code: str, timeout_seconds: float = 20.0):
    return d3_agent._run_child_bounded(
        [sys.executable, "-I", "-c", code],
        cwd=Path.cwd(),
        env=_env(),
        timeout_seconds=timeout_seconds,
    )


def test_runner_returns_child_output() -> None:
    returncode, stdout, _stderr, timed_out, limited = _run("print('hello')")
    assert returncode == 0
    assert stdout.strip() == "hello"
    assert not timed_out
    assert not limited


def test_runner_kills_child_after_timeout() -> None:
    _code, _out, _err, timed_out, _limited = _run(
        "import time; time.sleep(30)", timeout_seconds=1.0
    )
    assert timed_out


def test_runner_stops_child_that_prints_too_much() -> None:
    _code, stdout, _err, _timed_out, limited = _run(
        "import sys\nwhile True:\n    sys.stdout.write('x' * 10000)\n    sys.stdout.flush()\n"
    )
    assert limited
    assert len(stdout.encode()) <= d3_agent._MAX_CHILD_STDOUT_BYTES


def test_run_d3_agent_calls_the_runner_with_valid_arguments(tmp_path, monkeypatch) -> None:
    """Regression test: run_d3_agent must pass arguments the runner really accepts."""

    class FakeClient:
        def __init__(self) -> None:
            self.calls = []

        def complete(self, *, system: str, user: str) -> dict[str, object]:
            self.calls.append(1)
            return {
                "driver_code": (
                    "from ngsolve_agent.generated_driver_api import run\n"
                    "run(task_id='poisson_unit_square_smooth', maxh=0.2, order=2)\n"
                )
            }

    task = PoissonTask(maxh=0.2, order=2)

    def fake_runner(command, *, cwd, env, timeout_seconds):
        result = {
            "task": task.model_dump(mode="json"),
            "metrics": {
                "l2_error": 0.001,
                "h1_seminorm_error": 0.01,
                "free_dof_residual": 1e-12,
                "ndof": 125,
                "nelements": 54,
                "maxh": 0.2,
                "order": 2,
                "runtime_seconds": 0.1,
                "converged": True,
            },
        }
        return 0, json.dumps(result) + "\n", "", False, False

    monkeypatch.setattr(d3_agent, "_run_child_bounded", fake_runner)

    result = d3_agent.run_d3_agent(
        "Solve Poisson on the unit square.",
        FakeClient(),
        tmp_path,
        tmp_path,
        "poisson_unit_square_smooth",
    )

    assert result["status"] == "passed"
