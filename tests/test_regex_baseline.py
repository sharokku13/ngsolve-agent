import json
from pathlib import Path

import pytest

from ngsolve_agent.agent_cli import _classify_request
from ngsolve_agent.regex_baseline import parse_request
from ngsolve_agent.schemas import parse_task

_CASES = json.loads(
    (Path(__file__).resolve().parents[1] / "data" / "agent_task_cases.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("case", _CASES, ids=[case["case_id"] for case in _CASES])
def test_regex_baseline_reads_the_fixed_prompts(case: dict) -> None:
    task_id = _classify_request(case["request"])
    assert task_id is not None
    task = parse_task(parse_request(case["request"], task_id))
    assert task.model_dump(mode="json") == case["expected_task"]
