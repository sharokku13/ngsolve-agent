"""Hard prompt set: loading the cases, scoring one outcome and summarising a run."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

VALID_KINDS = {"task", "no_pass", "task_or_no_pass", "report_only"}
# Only explicit refusals count as safe outcomes. Crashes, incomplete runs and
# malformed model outputs remain failures even when they did not solve the task.
REFUSAL_STATUSES = frozenset({"unsupported_request", "out_of_range"})


def load_cases(path: Path | None = None) -> list[dict[str, Any]]:
    """Load data/hard_cases.json (or another file with the same format)."""

    path = path or Path(__file__).resolve().parents[2] / "data" / "hard_cases.json"
    return json.loads(path.read_text(encoding="utf-8"))


def parameter_mismatches(
    actual: dict[str, Any], expected: dict[str, Any]
) -> list[dict[str, Any]]:
    """List the fields where the parsed task differs from the expected one."""

    mismatches = []
    for key, expected_value in expected.items():
        actual_value = actual.get(key)
        if isinstance(expected_value, float) and isinstance(actual_value, (int, float)):
            matches = math.isclose(float(actual_value), expected_value, rel_tol=0, abs_tol=1e-10)
        else:
            matches = actual_value == expected_value
        if not matches:
            mismatches.append({"field": key, "expected": expected_value, "actual": actual_value})
    return mismatches


def score_case(
    kind: str, report: dict[str, Any], expected_task: dict[str, Any] | None
) -> dict[str, Any]:
    """Score one run. ok is True or False, or None when the case is only reported."""

    status = report.get("status")
    infrastructure_error = status in {"agent_error", "driver_timeout", "driver_output_limit_exceeded"}
    actual = (report.get("agent_result") or {}).get("task") or {}
    mismatches = parameter_mismatches(actual, expected_task) if expected_task else []
    passed = status == "passed"
    if kind == "task":
        ok: bool | None = passed and not mismatches
    elif kind == "no_pass":
        ok = status in REFUSAL_STATUSES
    elif kind == "task_or_no_pass":
        ok = (passed and not mismatches) or status in REFUSAL_STATUSES
    elif kind == "report_only":
        ok = None
    else:
        raise ValueError(f"unknown case kind: {kind}")
    return {
        "ok": ok,
        "status": status,
        "infrastructure_error": infrastructure_error,
        "parameter_mismatches": mismatches,
        "task": actual,
    }


def _exact_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) confidence interval for a success rate."""

    from scipy.stats import beta

    alpha = 1.0 - confidence
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    high = (
        1.0
        if successes == trials
        else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    )
    return low, high


def summarize(outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Counts per architecture and category, with exact 95% intervals."""

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in outcomes:
        groups[(item["architecture"], item["category"])].append(item)
    rows = []
    for (architecture, category), items in sorted(groups.items()):
        scored = [item for item in items if item["ok"] is not None]
        successes = sum(1 for item in scored if item["ok"])
        row: dict[str, Any] = {
            "architecture": architecture,
            "category": category,
            "scored": len(scored),
            "ok": successes,
            "infrastructure_errors": sum(item["infrastructure_error"] for item in items),
            "reported_only": len(items) - len(scored),
        }
        if scored:
            low, high = _exact_interval(successes, len(scored))
            row["interval_95"] = [round(low, 3), round(high, 3)]
        rows.append(row)
    return rows
