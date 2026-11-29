"""Patch pack 1: stop silent changes of user values, equalise refusal, remove the D3 example anchor.

Run once from the project folder (the one that contains src and tests):

    uv run python apply_patch_pack_1.py

All edits are checked first. If any anchor is missing the script changes nothing and says why.
To undo everything afterwards:  git checkout -- src tests
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(".")

# ---------------------------------------------------------------- agent_cli.py
CLI_REFUSAL_FUNCTION = '''def _refusal_reason(request: str, task_id: str | None) -> str | None:
    """Refuse explicit numbers outside the supported range before any model call."""

    if task_id is None:
        return None
    from pydantic import ValidationError

    from .regex_baseline import parse_request
    from .schemas import parse_task

    try:
        parse_task(parse_request(request, task_id))
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        return (
            f"The request states a value outside the supported range ({problems}). "
            "No model call or numerical solve was made."
        )
    return None


def run_agent(
'''

# ---------------------------------------------------------------- workflow.py
WORKFLOW_HELPER = '''_RANGE_ERROR_TYPES = {"greater_than", "greater_than_equal", "less_than", "less_than_equal"}


def _is_range_error(exc: Exception) -> bool:
    """True when a typed task was rejected only because a number is outside its range."""

    return isinstance(exc, ValidationError) and any(
        error["type"] in _RANGE_ERROR_TYPES for error in exc.errors()
    )


def build_d4_workflow(
'''

# ---------------------------------------------------------------- d1_agent.py
D1_HELPER = '''_RANGE_ERROR_TYPES = {"greater_than", "greater_than_equal", "less_than", "less_than_equal"}


def _is_range_error(exc: Exception) -> bool:
    """True when a typed task was rejected only because a number is outside its range."""

    return isinstance(exc, ValidationError) and any(
        error["type"] in _RANGE_ERROR_TYPES for error in exc.errors()
    )


def run_d1_agent(
'''

D1_OLD_FINISH_TOOL = '''    {
        "name": "finish",
        "description": "End the interaction after reviewing the current tool results.",
        "arguments": {},
    },
]
'''
D1_NEW_FINISH_TOOL = '''    {
        "name": "finish",
        "description": "End the interaction after reviewing the current tool results.",
        "arguments": {},
    },
    {
        "name": "unsupported",
        "description": (
            "Refuse the request. Use it when the request needs another problem than the "
            "allowlisted tasks (other boundary conditions, coefficients, geometry, equations) "
            "or states a value outside the allowed ranges. Never change a requested value "
            "to make it fit."
        ),
        "arguments": {"reason": "short explanation"},
    },
]
'''

D1_OLD_HANDLER_TRY = '''            try:
                result = handler(decision.arguments)
            except (NgException, OSError, ValueError, ArithmeticError, RuntimeError) as exc:
                result = {"error": f"{type(exc).__name__}: {exc}"}
'''
D1_NEW_HANDLER_TRY = '''            try:
                result = handler(decision.arguments)
            except (NgException, OSError, ValueError, ArithmeticError, RuntimeError) as exc:
                if _is_range_error(exc):
                    state["status"] = "out_of_range"
                    state["last_error"] = f"{type(exc).__name__}: {exc}"
                    state["trace"].append(
                        {
                            "step": step,
                            "tool": decision.tool,
                            "arguments": decision.arguments,
                            "result": {"error": state["last_error"]},
                        }
                    )
                    break
                result = {"error": f"{type(exc).__name__}: {exc}"}
'''

# ---------------------------------------------------------------- d3_agent.py
D3_EXAMPLE_PATTERN = re.compile(
    r'"and a call like `run\(task_id=\'poisson_unit_square_smooth\', maxh=0\.1, "\n'
    r'\s*"order=3\)`\. Pass every setting'
)
D3_EXAMPLE_NEW = (
    '"and a call of the form `run(task_id=\'<expected_task_id>\', maxh=<number from the request>)`. "\n'
    '            "Include only parameters whose value the request states or clearly implies; omit "\n'
    '            "every other parameter so its default applies, and never invent or reuse a value "\n'
    '            "that is not in the request. "\n'
    '            "Pass every setting'
)
D3_OLD_RETURN_SENTENCE = '"Return JSON with the single key driver_code containing the Python source."'
D3_NEW_RETURN_SENTENCE = (
    '"Return JSON with the single key driver_code containing the Python source. "\n'
    '            "If the request needs a different problem than the allowed tasks (other boundary "\n'
    '            "conditions, coefficients, geometry or equations) or states a value outside the "\n'
    '            "allowed ranges, return JSON with the single key unsupported set to true instead, "\n'
    '            "and never change a requested value."'
)
D3_OLD_SYSTEM = '"solver implementations. Return only a JSON object with driver_code."'
D3_NEW_SYSTEM = (
    '"solver implementations. Return only a JSON object with either driver_code or "\n'
    '        "unsupported set to true."'
)
D3_OLD_SOURCE = '    source = response.get("driver_code")\n'
D3_NEW_SOURCE = '''    if response.get("unsupported") is True:
        return {
            "status": "unsupported_request",
            "reason": "the model declined the request as outside the supported tasks",
            "run_id": run_id,
            "llm_calls": len(client.calls),
        }
    source = response.get("driver_code")
'''

# ---------------------------------------------------------------- llm_adapter.py
ADAPTER_D4_OLD = "If the request asks for anything else, return JSON "
ADAPTER_D4_NEW = (
    "Never change a value that the request states. If the request needs other boundary "
    "conditions, coefficients, geometry or equations, or states a value outside the allowed "
    "ranges, answer with the unsupported JSON object described next. "
    "If the request asks for anything else, return JSON "
)
ADAPTER_D1_OLD = '"recovery action. Do not claim a solve is correct before evaluate passes."'
ADAPTER_D1_NEW = (
    '"recovery action, but never change a value that the user requested. If the request "\n'
    '            "needs another problem, other boundary conditions, coefficients, geometry or "\n'
    '            "equations, or states a value outside the allowed ranges, call the unsupported "\n'
    '            "tool instead. Do not claim a solve is correct before evaluate passes."'
)

XFAIL_BLOCK = '''@pytest.mark.xfail(
    reason="Known gap: the keyword filter accepts these, but the solver would silently "
    "solve the fixed Dirichlet problem instead of the one that was asked for.",
    strict=False,
)
'''

# (path, "already applied" test, [(label, old, new)])  old may be a compiled regex
PLAN = [
    (
        "src/ngsolve_agent/agent_cli.py",
        lambda text: "_refusal_reason" in text,
        [
            ("more unsupported-problem keywords", '    "wave equation",\n)\n',
             '    "wave equation",\n    "neumann",\n    "robin",\n    "mixed boundary",\n'
             '    "mixed dirichlet",\n    "variable coefficient",\n    "varying coefficient",\n'
             '    "spatially varying",\n    "adaptive",\n    "nonlinear",\n    "time dependent",\n'
             '    "transient",\n    "anisotropic",\n)\n'),
            ("refusal function", "def run_agent(\n", CLI_REFUSAL_FUNCTION),
            ("use the refusal in run_agent",
             "    expected_task_id = _classify_request(request)\n    if expected_task_id is None:\n",
             "    expected_task_id = _classify_request(request)\n"
             "    refusal_reason = _refusal_reason(request, expected_task_id)\n"
             "    if expected_task_id is None or refusal_reason is not None:\n"),
            ("refusal reason text", '"reason": (', '"reason": refusal_reason or ('),
        ],
    ),
    (
        "src/ngsolve_agent/workflow.py",
        lambda text: "_is_range_error" in text,
        [
            ("range-error helper", "def build_d4_workflow(\n", WORKFLOW_HELPER),
            ("range errors get their own status",
             '                "status": "invalid_task",\n'
             '                "errors": [*state.get("errors", []), str(exc)],',
             '                "status": "out_of_range" if _is_range_error(exc) else "invalid_task",\n'
             '                "errors": [*state.get("errors", []), str(exc)],'),
            ("range errors end the run",
             '        if state.get("status") == "unsupported_request":\n            return END\n',
             '        if state.get("status") in {"unsupported_request", "out_of_range"}:\n            return END\n'),
        ],
    ),
    (
        "src/ngsolve_agent/d1_agent.py",
        lambda text: "out_of_range" in text,
        [
            ("range-error helper", "def run_d1_agent(\n", D1_HELPER),
            ("unsupported tool contract", D1_OLD_FINISH_TOOL, D1_NEW_FINISH_TOOL),
            ("unsupported tool handler",
             '        "finish": lambda _arguments: _finish(state),\n',
             '        "finish": lambda _arguments: _finish(state),\n'
             '        "unsupported": lambda arguments: {\n'
             '            "status": "unsupported_request",\n'
             '            "unsupported_reason": str(arguments.get("reason", ""))[:300],\n'
             '        },\n'),
            ("stop on range errors", D1_OLD_HANDLER_TRY, D1_NEW_HANDLER_TRY),
            ("stop after refusal",
             '        if state.get("status") in {"passed", "finished_incomplete"}:',
             '        if state.get("status") in {"passed", "finished_incomplete", "unsupported_request"}:'),
        ],
    ),
    (
        "src/ngsolve_agent/d3_agent.py",
        lambda text: "unsupported_request" in text,
        [
            ("neutral example in the driver contract", D3_EXAMPLE_PATTERN, D3_EXAMPLE_NEW),
            ("refusal sentence in the contract", D3_OLD_RETURN_SENTENCE, D3_NEW_RETURN_SENTENCE),
            ("system prompt", D3_OLD_SYSTEM, D3_NEW_SYSTEM),
            ("handle a refusal from the model", D3_OLD_SOURCE, D3_NEW_SOURCE),
        ],
    ),
    (
        "src/ngsolve_agent/llm_adapter.py",
        lambda text: "Never change a value that the request states" in text,
        [
            ("D4 prompt", ADAPTER_D4_OLD, ADAPTER_D4_NEW),
            ("D1 prompt", ADAPTER_D1_OLD, ADAPTER_D1_NEW),
        ],
    ),
    (
        "tests/test_workflow.py",
        lambda text: "unknown_field" in text,
        [
            ("the recovery test must use a non-range error",
             '{"maxh": 2.0, "order": 2},', '{"maxh": 0.2, "order": 2, "unknown_field": 1},'),
        ],
    ),
    (
        "tests/test_hard_cases.py",
        lambda text: '{"refuse_gate", "unsupported_variant"}' in text,
        [("unsupported variants are now refused by the scope check",
          '    if case["category"] == "refuse_gate":\n        assert routed is None\n',
          '    if case["category"] in {"refuse_gate", "unsupported_variant"}:\n        assert routed is None\n')],
    ),
    (
        "tests/test_negative_scope.py",
        lambda text: "@pytest.mark.xfail" not in text,
        [("the three known gaps are closed", XFAIL_BLOCK, "")],
    ),
]


def main() -> int:
    pending: list[tuple[Path, str, str]] = []
    for relative, already_done, edits in PLAN:
        path = ROOT / relative
        if not path.exists():
            if relative.startswith("tests/"):
                print(f"skip   {relative} (file not found)")
                continue
            print(f"MISSING FILE: {relative}. Run this script from the project folder.")
            return 1
        raw = path.read_bytes().decode("utf-8")
        newline = "\r\n" if "\r\n" in raw else "\n"
        text = raw.replace("\r\n", "\n")
        if already_done(text):
            print(f"skip   {relative} (already patched)")
            continue
        for label, old, new in edits:
            if isinstance(old, re.Pattern):
                matches = len(old.findall(text))
                updated = old.sub(lambda _m, new=new: new, text, count=1)
            else:
                matches = text.count(old)
                updated = text.replace(old, new, 1)
            if matches != 1:
                print(f"STOP: {relative}: '{label}' matched {matches} times, expected 1.")
                print("No file was changed. Send me this message and the file.")
                return 1
            text = updated
        pending.append((path, text, newline))
        print(f"ok     {relative}")

    for path, text, newline in pending:
        path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    print(f"\nPatched {len(pending)} file(s). Now run: uv run pytest")
    return 0


if __name__ == "__main__":
    sys.exit(main())