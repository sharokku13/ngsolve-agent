"""Show, case by case, where each architecture passed or failed on the hard prompt set.

Usage: uv run python examples/show_hard_case_matrix.py path/to/hard_cases.json [more files]
If the architectures were run in separate runs, pass all the files; they are merged
(a later file replaces an earlier one for the same case and architecture).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    outcomes: dict[tuple[str, str], dict] = {}
    for path in args.files:
        for item in json.loads(path.read_text(encoding="utf-8"))["outcomes"]:
            outcomes[(item["case_id"], item["architecture"])] = item
    architectures = sorted({arch for _, arch in outcomes})
    case_ids = sorted({case for case, _ in outcomes})

    marks = {True: "ok", False: "FAIL", None: "-"}
    print(f"{'case':<5}{'category':<23}" + "".join(f"{arch:<6}" for arch in architectures))
    for case in case_ids:
        row = [outcomes.get((case, arch)) for arch in architectures]
        category = next(item["category"] for item in row if item)
        cells = "".join(f"{marks[item['ok']] if item else '?':<6}" for item in row)
        print(f"{case:<5}{category:<23}{cells}")

    print("\nTotals (ok / scored; '-' cases are reported only):")
    for arch in architectures:
        items = [item for (_, a), item in outcomes.items() if a == arch]
        scored = [item for item in items if item["ok"] is not None]
        ok = sum(1 for item in scored if item["ok"])
        errors = sum(1 for item in items if item.get("infrastructure_error"))
        extra = f", infrastructure errors: {errors}" if errors else ""
        print(f"  {arch:<4} {ok}/{len(scored)}{extra}")

    print("\nFailures and reported-only runs:")
    for case in case_ids:
        for arch in architectures:
            item = outcomes.get((case, arch))
            if not item or item["ok"] is True:
                continue
            task = item["task"] or {}
            short = {key: value for key, value in task.items() if key != "task_id"}
            detail = (
                "; ".join(
                    f"{m['field']}: wanted {m['expected']}, got {m['actual']}"
                    for m in item["parameter_mismatches"]
                )
                or f"status {item['status']}"
            )
            tag = "report" if item["ok"] is None else "FAIL"
            print(f"  {case} {arch:<3} {tag:<6} status={item['status']:<20} task={short}  [{detail}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
