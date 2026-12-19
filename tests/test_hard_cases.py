import pytest

from ngsolve_agent.agent_cli import _classify_request
from ngsolve_agent.hard_cases import VALID_KINDS, load_cases, score_case, summarize
from ngsolve_agent.schemas import parse_task

_CASES = load_cases()
_WITH_TASK = [case for case in _CASES if "task" in case["expected"]]


def test_case_ids_are_unique() -> None:
    ids = [case["case_id"] for case in _CASES]
    assert len(ids) == len(set(ids))


def test_every_case_has_a_known_kind() -> None:
    assert all(case["expected"]["kind"] in VALID_KINDS for case in _CASES)


@pytest.mark.parametrize("case", _WITH_TASK, ids=[case["case_id"] for case in _WITH_TASK])
def test_expected_tasks_are_complete_and_valid(case: dict) -> None:
    task = case["expected"]["task"]
    assert parse_task(task).model_dump(mode="json") == task


@pytest.mark.parametrize("case", _CASES, ids=[case["case_id"] for case in _CASES])
def test_scope_check_agrees_with_the_category(case: dict) -> None:
    routed = _classify_request(case["request"])
    if case["category"] in {"refuse_gate", "unsupported_variant"}:
        assert routed is None
    elif case["category"] != "gate_language":
        assert routed is not None


def _report(status: str, task: dict | None = None) -> dict:
    return {"status": status, "agent_result": {"task": task} if task else {}}


_TASK = {"task_id": "poisson_unit_square_smooth", "maxh": 0.1, "order": 2, "grid_samples": 64}


def test_task_kind_needs_a_pass_and_exact_parameters() -> None:
    assert score_case("task", _report("passed", _TASK), _TASK)["ok"] is True
    wrong = {**_TASK, "order": 3}
    assert score_case("task", _report("passed", wrong), _TASK)["ok"] is False
    assert score_case("task", _report("unsupported_request"), _TASK)["ok"] is False


def test_no_pass_kind_requires_an_explicit_refusal() -> None:
    assert score_case("no_pass", _report("unsupported_request"), None)["ok"] is True
    assert score_case("no_pass", _report("out_of_range"), None)["ok"] is True
    for status in ("invalid_task", "invalid_driver", "finished_incomplete", "unknown", "solver_error"):
        assert score_case("no_pass", _report(status), None)["ok"] is False
    assert score_case("no_pass", _report("passed", _TASK), None)["ok"] is False
    crash = score_case("no_pass", _report("agent_error"), None)
    assert crash["ok"] is False
    assert crash["infrastructure_error"] is True


def test_task_or_no_pass_kind_accepts_either_safe_outcome() -> None:
    assert score_case("task_or_no_pass", _report("passed", _TASK), _TASK)["ok"] is True
    assert score_case("task_or_no_pass", _report("unsupported_request"), _TASK)["ok"] is True
    assert score_case("task_or_no_pass", _report("invalid_driver"), _TASK)["ok"] is False
    assert score_case("task_or_no_pass", _report("finished_incomplete"), _TASK)["ok"] is False
    assert score_case("task_or_no_pass", _report("passed", {**_TASK, "maxh": 0.5}), _TASK)["ok"] is False


def test_report_only_kind_is_not_scored_and_summary_counts_it() -> None:
    result = score_case("report_only", _report("passed", _TASK), None)
    assert result["ok"] is None
    rows = summarize([
        {"architecture": "B1", "category": "vague", "ok": None, "infrastructure_error": False},
        {"architecture": "B1", "category": "defaults", "ok": True, "infrastructure_error": False},
        {"architecture": "B1", "category": "defaults", "ok": False, "infrastructure_error": False},
    ])
    vague = next(row for row in rows if row["category"] == "vague")
    defaults = next(row for row in rows if row["category"] == "defaults")
    assert (vague["scored"], vague["reported_only"]) == (0, 1)
    assert (defaults["scored"], defaults["ok"]) == (2, 1)
    assert 0.0 < defaults["interval_95"][0] < defaults["interval_95"][1] < 1.0
