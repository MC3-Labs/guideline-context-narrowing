"""Loaders for AMEGA cases and guideline corpora.

Supports both local files and GCS-backed data for the full 24-case AMEGA study.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..schemas import Case, Passage


def parse_case_spec(spec: str) -> set[int]:
    """Parse a case-subset spec into a set of case numbers.

    Accepts comma-separated numbers and inclusive ranges, e.g.
    "1-20", "1,2,3", "1-5,10,15-20".
    """
    wanted: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid range {part!r}: start {lo} > end {hi}")
            wanted.update(range(lo, hi + 1))
        else:
            wanted.add(int(part))
    if not wanted:
        raise ValueError(f"Case spec {spec!r} selected no cases.")
    return wanted


def filter_cases(cases: list[Case], spec: str) -> list[Case]:
    """Restrict `cases` to those whose id maps to a case number in `spec`.

    The published AMEGA paper (npj Digital Medicine, Dec 2024) covers cases
    1-20; cases 21-24 were added to the benchmark repo in Jan 2026 and are all
    hepatology, which unbalances the specialty distribution. Pass "1-20" to
    reproduce the published scope.
    """
    from ..retrieval.dense import normalize_case_id

    wanted = parse_case_spec(spec)
    selected = [c for c in cases if int(normalize_case_id(c.id)) in wanted]
    if not selected:
        raise ValueError(
            f"Case spec {spec!r} matched none of the {len(cases)} loaded cases "
            f"(ids look like {[c.id for c in cases[:3]]})."
        )
    return selected


def load_cases(path: str | Path) -> list[Case]:
    """Load AMEGA-style cases from a local JSON file."""
    path = Path(path)
    with path.open() as f:
        raw = json.load(f)
    return [Case.model_validate(item) for item in raw]


def load_passages(path: str | Path) -> list[Passage]:
    """Load Passage JSONL or the raw dense-index `chunks.jsonl` format."""
    path = Path(path)
    return parse_passages_jsonl(path.read_text(), source=str(path))


def parse_passages_jsonl(data: str, *, source: str = "<memory>") -> list[Passage]:
    """Parse Passage JSONL or raw dense-index chunks from any storage backend."""
    passages: list[Passage] = []
    for index, line in enumerate(data.splitlines()):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if "id" in item:
            passages.append(Passage.model_validate(item))
        elif "chunk_id" in item:
            from ..retrieval.dense import chunk_to_passage

            passages.append(chunk_to_passage(item, index))
        else:
            raise ValueError(
                f"Unrecognized passage schema at {source}:{index + 1}; "
                "expected `id` or `chunk_id`."
            )
    return passages


def load_cases_gcs(
    bucket: str,
    blob_path: str,
    gcs_project: str | None = None,
) -> list[Case]:
    """Load cases JSON from GCS."""
    from ..storage import gcs_client, read_gcs_bytes

    gcs = gcs_client(project=gcs_project)
    raw = json.loads(read_gcs_bytes(gcs, bucket, blob_path).decode("utf-8"))
    return [Case.model_validate(item) for item in raw]


def load_passages_gcs(
    bucket: str,
    blob_path: str,
    gcs_project: str | None = None,
) -> list[Passage]:
    """Load passages JSONL from GCS."""
    from ..storage import gcs_client, read_gcs_bytes

    gcs = gcs_client(project=gcs_project)
    data = read_gcs_bytes(gcs, bucket, blob_path).decode("utf-8")
    return parse_passages_jsonl(data, source=f"gs://{bucket}/{blob_path}")
