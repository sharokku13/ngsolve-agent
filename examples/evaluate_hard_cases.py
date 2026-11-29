"""Run the hard prompt set on the regex baseline (B1) and on the LLM architectures D1, D3, D4.

The baseline needs no model. The LLM architectures need NGSOLVE_LLM_MODEL (and the other
NGSOLVE_LLM_* variables) exactly as for evaluate_agent_architectures.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path

from ngsolve_agent.agent_cli import run_agent
from ngsolve_agent.hard_cases import load_cases, score_case, summarize
from ngsolve_agent.llm_adapter import LLMSettings
from ngsolve_agent.regex_baseline import run_regex_baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architectures", nargs="+", choices=("b1", "d1", "d3", "d4"),
                        default=["b1", "d3", "d4"])
    parser.add_argument("--case", action="append", help="case ID, e.g. H07; repeat to select several")
    parser.add_argument("--category", action="append", help="category name; repeat to select several")
    parser.add_argument("--cases", type=Path, default=None,
                        help="case file (default: data/hard_cases.json); e.g. data/hard_cases_v2.json")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    cases = load_cases(args.cases)
    selected = [
        case for case in cases
        if (not args.case or case["case_id"] in args.case)
        and (not args.category or case["category"] in args.category)
    ]
    if not selected:
        parser.error("no cases match the filters")

    settings = None
    if any(name != "b1" for name in args.architectures):
        settings = LLMSettings.from_environment()
        if not settings.model:
            parser.error("set NGSOLVE_LLM_MODEL before running D1, D3 or D4")

    suite_id = datetime.now(UTC).strftime("hard-cases-%Y%m%dT%H%M%S%fZ")
    suite_dir = args.output_dir / "agent_benchmarks" / suite_id
    suite_dir.mkdir(parents=True, exist_ok=True)
    outcomes: list[dict] = []

    def save() -> Path:
        path = suite_dir / "hard_cases.json"
        path.write_text(json.dumps({
            "suite_id": suite_id,
            "provider": settings.provider if settings else None,
            "model": settings.model if settings else None,
            "architectures": [name.upper() for name in args.architectures],
            "outcomes": outcomes,
            "summary": summarize(outcomes),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    for case in selected:
        for name in args.architectures:
            case_dir = suite_dir / case["case_id"] / name
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    if name == "b1":
                        report = run_regex_baseline(case["request"], case_dir)
                    else:
                        report = run_agent(name, case["request"], case_dir, settings)
            except Exception as exc:  # keep a long run alive; the failure is recorded below
                report = {"status": "agent_error", "agent_result": {"error": f"{type(exc).__name__}: {exc}"},
                          "llm_calls": [], "duration_seconds": 0.0}
            expected = case["expected"]
            result = score_case(expected["kind"], report, expected.get("task"))
            outcomes.append({
                "case_id": case["case_id"], "category": case["category"],
                "architecture": name.upper(), "kind": expected["kind"], "request": case["request"],
                "duration_seconds": report.get("duration_seconds"),
                "llm_calls": len(report.get("llm_calls", [])), **result,
            })
            mark = {True: "ok", False: "FAIL", None: "report"}[result["ok"]]
            print(f"{case['case_id']} {name.upper():<2} {mark:<6} status={result['status']} task={result['task']}",
                  flush=True)
            path = save()

    print("\nSummary (ok/scored, exact 95% interval):")
    for row in summarize(outcomes):
        interval = row.get("interval_95")
        text = f"{row['ok']}/{row['scored']}" + (f"  {interval[0]:.2f}-{interval[1]:.2f}" if interval else "")
        extra = []
        if row["infrastructure_errors"]:
            extra.append(f"errors={row['infrastructure_errors']}")
        if row["reported_only"]:
            extra.append(f"report-only={row['reported_only']}")
        print(f"  {row['architecture']:<3} {row['category']:<20} {text} {' '.join(extra)}")
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())