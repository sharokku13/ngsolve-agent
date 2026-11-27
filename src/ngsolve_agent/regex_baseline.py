"""B1: a no-LLM baseline that reads the same prompts with regular expressions.

It uses the same scope check, the same typed schemas, the same solvers and the same
evaluator as the LLM architectures. Only the step "text -> task parameters" differs.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from .schemas import parse_task
from .task_registry import evaluate_task, solve_task

_NUMBER = r"(\d*\.?\d+(?:[eE][-+]?\d+)?)"
_MAXH = re.compile(
    r"(?:\bmaxh\b|\bmesh\s+size\b|\bh\b)(?:\s+(?:maxh|to|of|is))*\s*=?\s*" + _NUMBER,
    re.IGNORECASE,
)
_ORDER_NUMBER = re.compile(r"\b(?:polynomial\s+)?order\s*(?:of\s*|=\s*)?(\d+)\b", re.IGNORECASE)
_SAMPLES = re.compile(r"\b(\d+)\s+plot\s+samples\b", re.IGNORECASE)
_ORDER_WORDS = {"linear": 1, "quadratic": 2, "cubic": 3, "quartic": 4}


def parse_request(request: str, task_id: str) -> dict[str, object]:
    """Read the explicit settings from a request with regular expressions."""

    data: dict[str, object] = {"task_id": task_id}
    maxh = _MAXH.search(request)
    if maxh:
        data["maxh"] = float(maxh.group(1))
    if task_id == "poisson_unit_square_smooth":
        order = _ORDER_NUMBER.search(request)
        if order:
            data["order"] = int(order.group(1))
        else:
            for word, value in _ORDER_WORDS.items():
                if re.search(rf"\b{word}\b", request, re.IGNORECASE):
                    data["order"] = value
                    break
        samples = _SAMPLES.search(request)
        if samples:
            data["grid_samples"] = int(samples.group(1))
    return data


def run_regex_baseline(request: str, output_dir: Path, *, solve: bool = True) -> dict[str, Any]:
    """Run the baseline and return a report shaped like the one from run_agent."""

    from .agent_cli import _classify_request

    started = time.perf_counter()
    task_id = _classify_request(request)
    if task_id is None:
        result: dict[str, Any] = {"status": "unsupported_request"}
    else:
        try:
            task = parse_task(parse_request(request, task_id))
        except ValueError as exc:
            result = {"status": "invalid_task", "error": str(exc)}
        else:
            result = {"status": "parsed", "task": task.model_dump(mode="json")}
            if solve:
                metrics, _image = solve_task(task, output_dir / "figures")
                failures = evaluate_task(task, metrics.model_dump(mode="json"))
                result.update(
                    status="passed" if not failures else "verification_failed",
                    metrics=metrics.model_dump(mode="json"),
                    verification_failures=failures,
                )
    return {
        "architecture": "B1",
        "request": request,
        "status": result["status"],
        "duration_seconds": time.perf_counter() - started,
        "agent_result": result,
        "llm_calls": [],
    }
