"""The v2 prompts must slip past the keyword and number checks, so that the model itself is tested."""

from pathlib import Path

import pytest

from ngsolve_agent.agent_cli import _classify_request, _refusal_reason
from ngsolve_agent.hard_cases import load_cases

_CASES = load_cases(Path(__file__).resolve().parents[1] / "data" / "hard_cases_v2.json")


@pytest.mark.parametrize("case", _CASES, ids=[case["case_id"] for case in _CASES])
def test_v2_prompts_reach_the_model(case: dict) -> None:
    task_id = _classify_request(case["request"])
    assert task_id is not None
    assert _refusal_reason(case["request"], task_id) is None