"""Run the no-LLM regex baseline (B1) on the same fixed prompts as D1, D3 and D4."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from evaluate_agent_architectures import evaluate_case

from ngsolve_agent.regex_baseline import run_regex_baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="case ID; repeat to select several")
    parser.add_argument(
        "--no-solve",
        action="store_true",
        help="only read the parameters; skip the NGSolve run and the evaluator",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    cases = json.loads((project_root / "data" / "agent_task_cases.json").read_text("utf-8"))
    selected = [case for case in cases if not args.case or case["case_id"] in args.case]
    if args.case and {case["case_id"] for case in selected} != set(args.case):
        parser.error("one or more requested case IDs were not found")

    suite_id = datetime.now(UTC).strftime("regex-baseline-%Y%m%dT%H%M%S%fZ")
    suite_dir = args.output_dir / "agent_benchmarks" / suite_id
    suite_dir.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for case in selected:
        report = run_regex_baseline(
            case["request"], suite_dir / case["case_id"], solve=not args.no_solve
        )
        outcome = evaluate_case(report, case["expected_task"])
        outcomes.append({"case_id": case["case_id"], "architecture": "B1", **outcome})
        print(
            f"{case['case_id']}: parameters match = {outcome['task_parameters_match']}, "
            f"status = {outcome['status']}"
        )

    summary = {
        "suite_id": suite_id,
        "architecture": "B1 regex baseline, no LLM",
        "solved": not args.no_solve,
        "parameter_match": f"{sum(o['task_parameters_match'] for o in outcomes)}/{len(outcomes)}",
        "passed": f"{sum(o['passed'] for o in outcomes)}/{len(outcomes)}",
        "outcomes": outcomes,
    }
    path = suite_dir / "comparison.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"parameters matched: {summary['parameter_match']}; passed: {summary['passed']}")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
