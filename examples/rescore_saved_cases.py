"""Rescore saved outcomes with the current policy without running models or solvers."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ngsolve_agent.hard_cases import score_case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads(args.evidence.read_text(encoding="utf-8-sig"))
    cases = {
        case["case_id"]: case["expected"]
        for case in json.loads(args.cases.read_text(encoding="utf-8-sig"))
    }
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"ok": 0, "scored": 0})
    changes = []
    for outcome in evidence["outcomes"]:
        expected = cases[outcome["case_id"]]
        if outcome["kind"] != expected["kind"]:
            raise ValueError(f"case kind mismatch: {outcome['case_id']}")
        result = score_case(
            expected["kind"],
            {"status": outcome["status"], "agent_result": {"task": outcome.get("task", {})}},
            expected.get("task"),
        )
        if result["ok"] is not None:
            counts[outcome["architecture"]]["scored"] += 1
            counts[outcome["architecture"]]["ok"] += int(result["ok"])
        if result["ok"] != outcome["ok"]:
            changes.append({
                "case_id": outcome["case_id"],
                "architecture": outcome["architecture"],
                "status": outcome["status"],
                "previous_ok": outcome["ok"],
                "current_ok": result["ok"],
            })
    print(json.dumps({"counts": dict(counts), "changes": changes}, indent=2))


if __name__ == "__main__":
    main()
