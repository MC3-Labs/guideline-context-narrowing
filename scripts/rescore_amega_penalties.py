#!/usr/bin/env python3
"""Recompute AMEGA grade totals with penalties excluded from the denominator."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_kb_grounding.data import load_cases
from clinical_kb_grounding.eval import read_grade, rescore_amega_grade


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grades-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cases = load_cases(args.cases)
    rubric_by_question = {
        question.id: [item.model_dump() for item in question.rubric]
        for case in cases
        for question in case.questions
    }
    args.out.mkdir(parents=True, exist_ok=True)
    written = unchanged = unreadable = incomplete = 0
    max_absolute_delta = 0.0
    for path in sorted(args.grades_dir.glob("*.grade.json")):
        grade = read_grade(path)
        if grade is None:
            unreadable += 1
            continue
        rubric = rubric_by_question.get(grade.run.question_id)
        if rubric is None:
            incomplete += 1
            continue
        try:
            corrected = rescore_amega_grade(grade, rubric)
        except ValueError:
            incomplete += 1
            continue
        delta = corrected.total_score - grade.total_score
        max_absolute_delta = max(max_absolute_delta, abs(delta))
        unchanged += int(abs(delta) < 1e-15)
        destination = args.out / path.name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(corrected.model_dump_json(indent=2))
        os.replace(temporary, destination)
        written += 1

    summary = {
        "written": written,
        "unchanged": unchanged,
        "changed": written - unchanged,
        "unreadable": unreadable,
        "incomplete_or_unknown": incomplete,
        "max_absolute_score_delta": max_absolute_delta,
        "scoring_variant": "amega_penalty_v1",
    }
    (args.out / "_rescore_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if unreadable or incomplete:
        raise SystemExit(
            "Not all grades were rescored; repair or regrade the reported records before analysis."
        )


if __name__ == "__main__":
    main()