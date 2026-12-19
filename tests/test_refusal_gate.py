"""Tests for patch pack 1 (no model and no real solver needed)."""

from pathlib import Path

import pytest

from ngsolve_agent import d3_agent
from ngsolve_agent.agent_cli import _classify_request, run_agent
from ngsolve_agent.d1_agent import TOOL_CONTRACTS, run_d1_agent
from ngsolve_agent.llm_adapter import LLMSettings, make_task_interpreter, make_tool_selector
from ngsolve_agent.schemas import PoissonMetrics
from ngsolve_agent.workflow import build_d4_workflow

_POISSON = "poisson_unit_square_smooth"


@pytest.mark.parametrize("architecture", ["d1", "d3", "d4"])
@pytest.mark.parametrize(
    "prompt",
    [
        "Solve the manufactured Poisson problem on the unit square with mesh size 0.001.",
        "Solve the manufactured Poisson problem on the unit square with order 9 elements.",
        "Solve the manufactured Poisson problem on the unit square with mesh size 5.",
        "Solve the steady Stokes flow around a cylinder in a channel with mesh size 0.5.",
    ],
)
def test_out_of_range_numbers_are_refused_before_any_model_call(
    architecture: str, prompt: str, tmp_path: Path
) -> None:
    report = run_agent(architecture, prompt, tmp_path, LLMSettings(model="unused"))

    assert report["status"] == "unsupported_request"
    assert report["llm_calls"] == []
    assert "outside the supported range" in report["agent_result"]["reason"]


@pytest.mark.parametrize(
    "prompt",
    [
        "Solve Poisson on the unit square with Neumann boundary conditions on all sides.",
        "Solve Poisson on the unit square with mixed Dirichlet and Neumann boundary conditions.",
        "Solve Poisson on the unit square with a variable coefficient.",
        "Solve Poisson on the unit square with Robin boundary conditions.",
        "Solve Poisson on the unit square with adaptive mesh refinement.",
    ],
)
def test_unsupported_variants_are_refused_by_the_scope_check(prompt: str) -> None:
    assert _classify_request(prompt) is None


def test_supported_prompts_are_not_refused() -> None:
    prompt = "Solve the manufactured Poisson problem on the unit square with mesh size 0.1."
    assert _classify_request(prompt) == _POISSON


def test_d4_stops_instead_of_retrying_when_a_value_is_out_of_range(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def interpreter(_request: str, errors: list[str]) -> dict[str, object]:
        calls.append(list(errors))
        return {"maxh": 0.001}

    workflow = build_d4_workflow(interpreter, tmp_path, max_attempts=2)
    result = workflow.invoke({"request": "Solve the unit-square Poisson benchmark"})

    assert result["status"] == "out_of_range"
    assert len(calls) == 1


def _working_solver(task, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "solution.png"
    image_path.write_bytes(b"test plot")
    return (
        PoissonMetrics(
            l2_error=0.01,
            h1_seminorm_error=0.1,
            free_dof_residual=1e-12,
            ndof=100,
            nelements=128,
            maxh=task.maxh,
            order=task.order,
            runtime_seconds=0.2,
            converged=True,
        ),
        image_path,
    )


def test_d1_stops_when_a_requested_value_is_out_of_range(tmp_path: Path) -> None:
    calls: list[int] = []

    def select_tool(_request, _state, _tools):
        calls.append(1)
        return {"tool": "set_task", "arguments": {"task": {"maxh": 0.001}}}

    result = run_d1_agent("Solve the unit-square Poisson benchmark", select_tool, tmp_path)

    assert result["status"] == "out_of_range"
    assert len(calls) == 1


def test_d1_can_decline_with_the_unsupported_tool(tmp_path: Path) -> None:
    def select_tool(_request, _state, _tools):
        return {"tool": "unsupported", "arguments": {"reason": "Neumann boundary conditions"}}

    result = run_d1_agent("Solve Poisson with Neumann conditions", select_tool, tmp_path)

    assert result["status"] == "unsupported_request"
    assert any(tool["name"] == "unsupported" for tool in TOOL_CONTRACTS)


def test_d1_still_recovers_from_a_malformed_call(tmp_path: Path) -> None:
    decisions = iter(
        [
            {"tool": "set_task", "arguments": {"task": {"parameters": {"maxh": 0.2}}}},
            {"tool": "set_task", "arguments": {"task": {"maxh": 0.2, "order": 2}}},
            {"tool": "run_solver", "arguments": {}},
            {"tool": "evaluate", "arguments": {}},
        ]
    )

    result = run_d1_agent(
        "Solve the unit-square Poisson benchmark",
        lambda _request, _state, _tools: next(decisions),
        tmp_path,
        solver=_working_solver,
    )

    assert result["status"] == "passed"


class _FakeClient:
    def __init__(self, response: dict[str, object]) -> None:
        self.response = response
        self.calls: list[int] = []
        self.prompts: list[str] = []

    def complete(self, *, system: str, user: str) -> dict[str, object]:
        self.calls.append(1)
        self.prompts.append(user)
        return self.response


def test_d3_can_decline_and_never_runs_a_child(tmp_path: Path, monkeypatch) -> None:
    def must_not_run(*_args, **_kwargs):
        raise AssertionError("the child process must not start")

    monkeypatch.setattr(d3_agent, "_run_child_bounded", must_not_run)

    result = d3_agent.run_d3_agent(
        "Solve Poisson with Neumann conditions",
        _FakeClient({"unsupported": True}),
        tmp_path,
        tmp_path,
        _POISSON,
    )

    assert result["status"] == "unsupported_request"


def test_d3_prompt_has_no_numeric_example_to_copy(tmp_path: Path) -> None:
    client = _FakeClient({"unsupported": True})
    d3_agent.run_d3_agent("Solve Poisson.", client, tmp_path, tmp_path, _POISSON)

    prompt = client.prompts[0]
    assert "maxh=0.1" not in prompt
    assert "order=3" not in prompt
    assert "never invent" in prompt


def test_d1_and_d4_prompts_forbid_changing_requested_values() -> None:
    class Spy:
        def __init__(self) -> None:
            self.systems: list[str] = []

        def complete(self, *, system: str, user: str) -> dict[str, object]:
            self.systems.append(system)
            return {}

    spy = Spy()
    make_task_interpreter(spy)("request", [])
    make_tool_selector(spy)("request", {}, [])

    assert len(spy.systems) == 2
    assert all("never change a value" in system.lower() for system in spy.systems)