"""Chunk a corpus of guideline-style documents into `Passage` JSONL.

Accepts a directory of `.txt` / `.md` files. Each file should begin with a
YAML-style header (optional) containing at minimum a `source:` line, e.g.

    ---
    source: ACC/AHA 2023 AFib Guideline
    year: 2023
    topic_tags: [afib, anticoagulation]
    ---

    <body text>

Files without a header are accepted; the filename stem becomes the source.
PDF ingestion is intentionally not built in — convert to .txt first
(`pdftotext`) to keep the dependency surface small and avoid shipping any
copyrighted binary fixtures.

Usage:
    python scripts/build_corpus.py \\
        --in data/guidelines/cardiology \\
        --out data/processed/cardiology_passages.jsonl \\
        --chunk-tokens 400 --overlap 80
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


_HEADER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_WORD_RE = re.compile(r"\S+")


@dataclass
class DocMeta:
    source: str
    year: int | None = None
    section: str | None = None
    topic_tags: list[str] = field(default_factory=list)


def _parse_header(text: str, default_source: str) -> tuple[DocMeta, str]:
    m = _HEADER_RE.match(text)
    if not m:
        return DocMeta(source=default_source), text
    meta: dict = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    tags_raw = meta.get("topic_tags", "")
    tags = [t.strip().strip("[]\"' ") for t in tags_raw.strip("[]").split(",") if t.strip()]
    year = None
    if meta.get("year", "").isdigit():
        year = int(meta["year"])
    return (
        DocMeta(
            source=meta.get("source", default_source),
            year=year,
            section=meta.get("section") or None,
            topic_tags=tags,
        ),
        text[m.end():],
    )


def _chunks(text: str, max_tokens: int, overlap: int) -> list[str]:
    words = _WORD_RE.findall(text)
    if not words:
        return []
    out: list[str] = []
    step = max(1, max_tokens - overlap)
    for start in range(0, len(words), step):
        window = words[start:start + max_tokens]
        if not window:
            break
        out.append(" ".join(window))
        if start + max_tokens >= len(words):
            break
    return out


def build(input_dir: Path, out: Path, chunk_tokens: int, overlap: int) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as fout:
        for p in sorted(input_dir.rglob("*")):
            if p.suffix.lower() not in {".txt", ".md"}:
                continue
            raw = p.read_text(encoding="utf-8")
            meta, body = _parse_header(raw, default_source=p.stem)
            for i, ch in enumerate(_chunks(body, chunk_tokens, overlap)):
                rec = {
                    "id": f"{p.stem}-{i:04d}",
                    "source": meta.source,
                    "section": meta.section,
                    "text": ch,
                    "year": meta.year,
                    "topic_tags": meta.topic_tags,
                }
                fout.write(json.dumps(rec) + "\n")
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="input_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk-tokens", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=80)
    args = ap.parse_args()
    n = build(args.input_dir, args.out, args.chunk_tokens, args.overlap)
    print(f"Wrote {n} passages -> {args.out}")


if __name__ == "__main__":
    main()
