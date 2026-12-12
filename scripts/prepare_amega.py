"""Convert AMEGA CSV release (DATEXIS/AMEGA-benchmark) into our schema.

The AMEGA dataset license asks users *not* to publicly share its examples (to
avoid contamination). The assembled `cases.json` this script produces must
stay out of git — it's covered by data/processed/* and data/amega/* in
.gitignore. It's fine to keep a copy in the private GCS bucket, which is what
the --gcs input/output mode below does.

Two independent axes:
  - Input source:  --amega-root (local AMEGA-benchmark clone) or --gcs
  - Output target: --out (local path) and, for --gcs, upload to GCS unless
                    --no-upload is passed

Usage:
    # Cardiology pilot from a local clone (original workflow)
    python scripts/prepare_amega.py \\
        --amega-root data/external/amega-benchmark \\
        --specialty Cardiology \\
        --out data/amega/cardiology.json

    # Full 24-case study from the CSVs already uploaded to GCS
    python scripts/prepare_amega.py --gcs --out data/processed/amega_full.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

DEFAULT_BUCKET = "your-gcs-bucket"
DEFAULT_GCS_PREFIX = "llm_w_wo_kb/amega"
DEFAULT_GCS_PROJECT = "your-gcp-project"
DEFAULT_OUTPUT_BLOB = "llm_w_wo_kb/amega/cases.json"

TABLE_FILES = {
    "cases": "cases.csv",
    "questions": "questions.csv",
    "sections": "sections.csv",
    "criteria": "criteria.csv",
}


def _parse_csv_text(text: str) -> list[dict]:
    # GCS returns raw CRLF bytes while local text mode translates them to LF.
    # Normalize first so quoted multiline fields produce byte-identical JSON
    # regardless of where the same source CSV was read.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return list(csv.DictReader(io.StringIO(normalized)))


def _load_local_tables(amega_root: Path) -> dict[str, list[dict]]:
    tables = {}
    for name, filename in TABLE_FILES.items():
        path = amega_root / "data" / filename
        # AMEGA CSVs are UTF-8 with a BOM; utf-8-sig strips it transparently.
        tables[name] = _parse_csv_text(path.read_text(encoding="utf-8-sig"))
    return tables


def _load_gcs_tables(
    bucket: str, prefix: str, gcs_project: str | None
) -> dict[str, list[dict]]:
    from clinical_kb_grounding.storage import gcs_client, read_gcs_text

    gcs = gcs_client(project=gcs_project)
    tables = {}
    for name, filename in TABLE_FILES.items():
        text = read_gcs_text(gcs, bucket, f"{prefix}/{filename}")
        tables[name] = _parse_csv_text(text.lstrip("﻿"))
    return tables


def build_subset(tables: dict[str, list[dict]], specialty: str | None) -> list[dict]:
    cases = tables["cases"]
    questions = tables["questions"]
    sections = tables["sections"]
    criteria = tables["criteria"]

    # Index rubric criteria by (case_id, question_id, section_id)
    crit_by_qs: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for c in criteria:
        crit_by_qs[(c["case_id"], c["question_id"], c["section_id"])].append(c)

    # Index sections by (case_id, question_id)
    sec_by_q: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in sections:
        sec_by_q[(s["case_id"], s["question_id"])].append(s)

    # Index questions by case_id
    q_by_case: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        q_by_case[q["case_id"]].append(q)

    out: list[dict] = []
    for case in cases:
        if specialty and specialty.lower() not in case["case_branch"].lower():
            continue
        cid = case["case_id"]
        case_obj = {
            "id": f"amega-{cid}",
            "specialty": case["case_branch"],
            "vignette": case["case_str"],
            "questions": [],
        }
        for q in q_by_case.get(cid, []):
            qid = q["question_id"]
            rubric_items: list[dict] = []
            for sec in sec_by_q.get((cid, qid), []):
                sid = sec["section_id"]
                # One rubric item per (section, criterion) pair, weighted
                # by the criterion score.
                for crit in crit_by_qs.get((cid, qid, sid), []):
                    try:
                        weight = float(crit.get("criteria_score_possible") or 1.0)
                    except ValueError:
                        weight = 1.0
                    rubric_items.append({
                        "id": f"c{cid}q{qid}s{sid}crit{crit['criteria_id']}",
                        "description": (
                            f"[{sec['section_title']}] {crit['criteria_str']}"
                        ),
                        "weight": weight,
                        "safety_critical": weight < 0,
                    })
            case_obj["questions"].append({
                "id": f"amega-{cid}-q{qid}",
                "case_id": case_obj["id"],
                "text": q["question_str"],
                "rubric": rubric_items,
                "labels": {},  # to be filled in by docs/labels protocol
                "oracle_passage_ids": [],  # unused: oracle arm is document-level, see retrieval/dense.py
            })
        if case_obj["questions"]:
            out.append(case_obj)
    return out


def _validate(subset: list[dict]) -> None:
    """Round-trip every case through the pydantic schema to catch drift early."""
    from clinical_kb_grounding.schemas import Case

    for case_obj in subset:
        Case.model_validate(case_obj)


def _score_check(subset: list[dict], tables: dict[str, list[dict]]) -> None:
    """Warn (don't fail) if rubric weights don't sum to the AMEGA-published
    question_score_possible — a cheap sanity check on the join logic."""
    possible_by_q = {
        (q["case_id"], q["question_id"]): float(q["question_score_possible"])
        for q in tables["questions"]
        if q.get("question_score_possible")
    }
    mismatches = 0
    for case_obj in subset:
        cid = case_obj["id"].removeprefix("amega-")
        for q in case_obj["questions"]:
            qid = q["id"].rsplit("-q", 1)[-1]
            expected = possible_by_q.get((cid, qid))
            actual = sum(max(r["weight"], 0.0) for r in q["rubric"])
            if expected is not None and abs(actual - expected) > 0.01:
                mismatches += 1
                print(
                    f"  WARNING: case {cid} q{qid}: rubric weights sum to "
                    f"{actual}, AMEGA question_score_possible is {expected}"
                )
    if mismatches == 0:
        print("  Score check OK: rubric weights match AMEGA's published question scores.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--amega-root", type=Path, help="Local AMEGA-benchmark clone.")
    source.add_argument("--gcs", action="store_true", help="Read CSVs from GCS instead.")
    ap.add_argument("--bucket", default=DEFAULT_BUCKET, help="GCS bucket (with --gcs).")
    ap.add_argument("--gcs-prefix", default=DEFAULT_GCS_PREFIX, help="GCS prefix for the CSVs (with --gcs).")
    ap.add_argument("--gcs-project", default=DEFAULT_GCS_PROJECT, help="GCS billing project (with --gcs).")
    ap.add_argument(
        "--specialty", type=str, default=None,
        help="Substring match against AMEGA's case_branch column. Omit for all specialties.",
    )
    ap.add_argument("--out", type=Path, required=True, help="Local output path (never commit this file).")
    ap.add_argument(
        "--upload", action="store_true", default=None,
        help="Upload the result to gs://<bucket>/llm_w_wo_kb/amega/cases.json (default: on with --gcs).",
    )
    ap.add_argument("--no-upload", dest="upload", action="store_false")
    args = ap.parse_args()

    if args.amega_root:
        if not (args.amega_root / "data" / "cases.csv").exists():
            raise SystemExit(
                f"AMEGA data not found at {args.amega_root}/data/cases.csv. "
                f"Clone https://github.com/DATEXIS/AMEGA-benchmark there first."
            )
        tables = _load_local_tables(args.amega_root)
        upload = bool(args.upload)  # default off for local-clone mode
    else:
        print(f"Loading AMEGA CSVs from gs://{args.bucket}/{args.gcs_prefix}/ …")
        tables = _load_gcs_tables(args.bucket, args.gcs_prefix, args.gcs_project)
        upload = args.upload if args.upload is not None else True  # default on for --gcs

    subset = build_subset(tables, args.specialty)
    if not subset:
        raise SystemExit(f"No cases matched specialty={args.specialty!r}. Check case_branch values.")

    print("Validating against Case/Question/RubricItem schema …")
    _validate(subset)
    _score_check(subset, tables)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(subset, f, indent=2)

    n_q = sum(len(c["questions"]) for c in subset)
    n_r = sum(len(q["rubric"]) for c in subset for q in c["questions"])
    print(f"Wrote {len(subset)} cases, {n_q} questions, {n_r} rubric items -> {args.out}")

    if upload:
        from clinical_kb_grounding.storage import gcs_client, upload_gcs_bytes

        gcs = gcs_client(project=args.gcs_project)
        with args.out.open("rb") as f:
            upload_gcs_bytes(gcs, args.bucket, DEFAULT_OUTPUT_BLOB, f.read(), "application/json")
        print(f"Uploaded to gs://{args.bucket}/{DEFAULT_OUTPUT_BLOB}")


if __name__ == "__main__":
    main()
