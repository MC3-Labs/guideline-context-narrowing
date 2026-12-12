#!/usr/bin/env python3
"""Item 2.2 — oracle-context construction from the 2.1 gold spans.

For each question with >= 1 accepted gold span:
  gold_padded      the question's gold spans (document order, one [P#] passage
                   each) placed at seeded random slots among filler passages
                   drawn from a different case's guideline in a different
                   specialty, padded to TARGET_CHARS (the relevant k=5 arm's
                   median context length, so oracle vs relevant k=5 is
                   length-matched as well as oracle vs no context).
  distractor_only  the same layout with each gold span replaced by a
                   length-matched (+-15 %) sentence window from the same filler
                   guideline, identical filler, identical slots. The pair
                   differs only in the content of the gold slots.

Filler and replacement text are sentence-complete blocks re-cut from the
chunk corpus (same register as the gold spans). Nothing from the question's
own guideline enters either context. Prompt layout is recorded as
`evidence_first_case_question_last_v1` (upstream `_build_evidence_user_prompt`),
pending the Phase 4 position ablation.

Outputs: results_v2/phase2/oracle_contexts/{contexts.jsonl,manifest.json} (+ GCS mirror),
         outputs/oracle_context_summary.csv
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import OUT, ROOT, cases, norm, verdicts  # noqa: E402

GOLD = ROOT / "results_v2/phase2/gold_passages/gold_passages.jsonl"
OUT_DIR = ROOT / "results_v2/phase2/oracle_contexts"
GCS_PREFIX = "llm_w_wo_kb/results_v2/phase2/oracle_contexts"
CHUNKS = ROOT / "data/processed/indexes/bge-m3/chunks.jsonl"
TARGET_CHARS = 10_700          # relevant k=5 median context length (chars)
FILLER_BLOCK_CHARS = 1_800     # ~ one production chunk
SEED = 20260918
PROMPT_VARIANT = "evidence_first_case_question_last_v1"


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if len(s.strip()) > 20]


def doc_sentences(chunks: list[dict]) -> list[str]:
    """Sentence stream of one guideline, overlap between chunks removed."""
    text = ""
    for c in chunks:
        t = c["text"]; ov = 0
        for n in range(min(400, len(text), len(t)), 20, -1):
            if text[-n:] == t[:n]:
                ov = n; break
        text += t[ov:]
    return sentences(text)


def window(sents: list[str], start: int, target: int) -> str:
    out, i = [], start
    while i < len(sents) and sum(len(s) + 1 for s in out) < target:
        out.append(sents[i]); i += 1
    return " ".join(out)


def matched_span(sents: list[str], target: int, rng: random.Random, used: set[int]) -> tuple[str, int]:
    """Contiguous sentence window whose length is within 15 % of target, unused start."""
    best = None
    for _ in range(400):
        st = rng.randrange(len(sents))
        if st in used:
            continue
        w = window(sents, st, target)
        if 0.85 * target <= len(w) <= 1.15 * target or (best is None):
            best = (w, st)
            if 0.85 * target <= len(w) <= 1.15 * target:
                break
    used.add(best[1])
    return best


def main() -> None:
    rows = [json.loads(l) for l in GOLD.read_text().splitlines() if l.strip()]
    gold_by_q: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["accepted"]:
            gold_by_q[r["question_id"]].append(r)
    chunks = [json.loads(l) for l in CHUNKS.read_text().splitlines() if l.strip()]
    by_pdf: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_pdf[c["pdf"]].append(c)
    sent_cache: dict[str, list[str]] = {}
    case_spec = {c["id"]: c["specialty"] for c in cases()}
    from clinical_kb_grounding.retrieval.dense import CASE_TO_PDF, _pdf_to_source
    pdf_of_case = {f"amega-{n}": p for n, p in CASE_TO_PDF.items()}
    v = verdicts()
    quotes_by_q = {q: set(g.quote_norm) - {""} for q, g in v.groupby("question_id")}

    out_rows, summary = [], []
    for qid in sorted(gold_by_q, key=lambda x: (int(x.split("-")[1]), int(x.split("q")[1]))):
        case_id = qid.rsplit("-q", 1)[0]
        rng = random.Random(f"{SEED}:{qid}")
        own_pdf = pdf_of_case[case_id]
        # filler guideline: a case 1-20 PDF from a different specialty, seeded
        cands = sorted({pdf_of_case[c] for c in pdf_of_case
                        if int(c.split("-")[1]) <= 20 and pdf_of_case[c] != own_pdf
                        and case_spec[c] != case_spec[case_id]})
        filler_pdf = rng.choice(cands)
        if filler_pdf not in sent_cache:
            sent_cache[filler_pdf] = doc_sentences(sorted(by_pdf[filler_pdf], key=lambda c: c["chunk_id"]))
        sents = sent_cache[filler_pdf]
        used: set[int] = set()

        gold = sorted(gold_by_q[qid], key=lambda r: (int(r["chunk_id"]), r["char_start"]))
        # merge spans that share a chunk and overlap
        gold_passages: list[dict] = []
        for g in gold:
            if gold_passages and gold_passages[-1]["chunk_id"] == g["chunk_id"] and \
                    g["char_start"] < gold_passages[-1]["char_end"]:
                p = gold_passages[-1]
                if g["char_end"] > p["char_end"]:
                    p["text"] = p["text"] + g["span"][p["char_end"] - g["char_start"]:]
                    p["char_end"] = g["char_end"]
                p["item_ids"].append(g["item_id"])
            else:
                gold_passages.append({"chunk_id": g["chunk_id"], "char_start": g["char_start"],
                                      "char_end": g["char_end"], "text": g["span"], "item_ids": [g["item_id"]],
                                      "source": g["source"]})
        gold_chars = sum(len(p["text"]) for p in gold_passages)
        n_filler = max(1, round((TARGET_CHARS - gold_chars) / FILLER_BLOCK_CHARS))
        filler = []
        for _ in range(n_filler):
            w, st = matched_span(sents, FILLER_BLOCK_CHARS, rng, used)
            filler.append(w)
        # slots: gold passages at seeded random positions among the filler
        n_slots = len(gold_passages) + len(filler)
        gold_slots = sorted(rng.sample(range(n_slots), len(gold_passages)))
        replacements = [matched_span(sents, len(p["text"]), rng, used)[0] for p in gold_passages]
        assert not any(q in norm(" ".join(filler + replacements)) for q in quotes_by_q.get(qid, set())), qid
        src_f = _pdf_to_source(filler_pdf)
        for arm, gold_texts in [("gold_padded", [p["text"] for p in gold_passages]),
                                ("distractor_only", replacements)]:
            passages, gi, fi = [], 0, 0
            for slot in range(n_slots):
                if slot in gold_slots:
                    p = gold_passages[gi]
                    passages.append({"id": f"{qid}-{arm}-P{slot + 1}", "source": p["source"] if arm == "gold_padded" else src_f,
                                     "text": gold_texts[gi], "is_gold_slot": True,
                                     "is_gold": arm == "gold_padded", "item_ids": p["item_ids"] if arm == "gold_padded" else [],
                                     "chunk_id": p["chunk_id"] if arm == "gold_padded" else None})
                    gi += 1
                else:
                    passages.append({"id": f"{qid}-{arm}-P{slot + 1}", "source": src_f, "text": filler[fi],
                                     "is_gold_slot": False, "is_gold": False, "item_ids": [], "chunk_id": None})
                    fi += 1
            total = sum(len(p["text"]) for p in passages)
            out_rows.append({"question_id": qid, "case_id": case_id, "arm": arm, "prompt_variant": PROMPT_VARIANT,
                             "filler_pdf": filler_pdf, "own_pdf": own_pdf, "n_passages": len(passages),
                             "gold_slots": gold_slots, "total_chars": total,
                             "gold_chars": sum(len(t) for t in gold_texts), "passages": passages, "seed": SEED})
            summary.append({"question_id": qid, "arm": arm, "n_passages": len(passages), "n_gold_slots": len(gold_slots),
                            "total_chars": total, "gold_slot_chars": sum(len(t) for t in gold_texts),
                            "gold_ratio": round(sum(len(t) for t in gold_texts) / total, 3),
                            "n_gold_criteria": sum(len(p["item_ids"]) for p in gold_passages), "filler_pdf": filler_pdf})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "contexts.jsonl").write_text("\n".join(json.dumps(r) for r in out_rows) + "\n")
    s = pd.DataFrame(summary); s.to_csv(OUT / "oracle_context_summary.csv", index=False)
    gp = s[s.arm == "gold_padded"]; do = s[s.arm == "distractor_only"]
    pair_len_diff = (gp.set_index("question_id").total_chars - do.set_index("question_id").total_chars).abs()
    manifest = {"built": datetime.now(timezone.utc).isoformat(), "seed": SEED, "target_chars": TARGET_CHARS,
                "filler_block_chars": FILLER_BLOCK_CHARS, "prompt_variant": PROMPT_VARIANT,
                "gold_passages_sha256": hashlib.sha256(GOLD.read_bytes()).hexdigest(),
                "chunks_sha256": hashlib.sha256(CHUNKS.read_bytes()).hexdigest(),
                "n_questions": int(gp.shape[0]), "n_gold_criteria": int(gp.n_gold_criteria.sum()),
                "mean_total_chars": float(gp.total_chars.mean()), "mean_gold_ratio": float(gp.gold_ratio.mean()),
                "max_pair_length_diff_chars": int(pair_len_diff.max()),
                "layout": "gold spans at seeded random slots among ~1.8K-char filler blocks from a different-specialty guideline; "
                          "distractor_only replaces each gold span with a +-15% length-matched sentence window from the same filler guideline"}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "layout"}, indent=2))
    print(gp[["n_passages", "n_gold_slots", "total_chars", "gold_ratio"]].describe().round(2).to_string())
    from clinical_kb_grounding.storage import gcs_client, upload_dir
    n = upload_dir(gcs_client(project="your-gcp-project"), "your-gcs-bucket", OUT_DIR, GCS_PREFIX)
    print(f"uploaded {n} files to gs://your-gcs-bucket/{GCS_PREFIX}/")


if __name__ == "__main__":
    main()
