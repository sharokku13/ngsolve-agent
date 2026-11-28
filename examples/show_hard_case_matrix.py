"""Show, case by case, where each architecture passed or failed on the hard prompt set.

Usage: uv run python examples/show_hard_case_matrix.py path\to\hard_cases.json [more files]
If the architectures were run in separate runs, pass all the files; they are merged.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

from scipy.stats import binomtest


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
    print(f"{'case':<5}{'category':<21}" + "".join(f"{arch:<6}" for arch in architectures))
    for case in case_ids:
        row = [outcomes.get((case, arch)) for arch in architectures]
        category = next(item["category"] for item in row if item)
        cells = "".join(f"{marks[item['ok']] if item else '?':<6}" for item in row)
        print(f"{case:<5}{category:<21}{cells}")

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

    print("\nPaired comparison on the same cases (exact sign test on the cases where they differ):")
    for first, second in combinations(architectures, 2):
        only_first = only_second = 0
        for case in case_ids:
            a, b = outcomes.get((case, first)), outcomes.get((case, second))
            if not a or not b or a["ok"] is None or b["ok"] is None:
                continue
            only_first += bool(a["ok"]) and not b["ok"]
            only_second += bool(b["ok"]) and not a["ok"]
        differing = only_first + only_second
        p_value = binomtest(only_first, differing, 0.5).pvalue if differing else 1.0
        print(f"  {first} vs {second}: only {first} ok = {only_first}, only {second} ok = {only_second}, p = {p_value:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())