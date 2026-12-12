#!/usr/bin/env python3
"""Item 2.3 — retriever comparison on retrieval metrics only (no generations).

For each config, retrieve top-10 for every question (query = vignette +
question, as in every arm of the study) and score criterion-level recall@k
(k = 3, 5, 10) of the gold passage for each SUPPORTED criterion, with the
1.2 matching rule: a criterion is recalled iff a retrieved chunk contains the
gold quote (normalised, first 160 chars). Until 2.1 delivers Sonnet-extracted
spans, the gold quote is the audit's machine-verified verbatim quote; pass
--gold to rescore with 2.1's `gold_passages.jsonl`.

Configs
  bge-m3            dense, existing production retriever (also checked against the stored contexts)
  medcpt            dense, ncbi/MedCPT (index in GCS; queries encoded live)
  bm25              BM25Okapi over the same chunks
  hybrid            reciprocal-rank fusion of bm25 and bge-m3 top-100 (k_rrf = 60)
  hybrid+rerank     hybrid top-50 re-scored by ncbi/MedCPT-Cross-Encoder (pinned revision)
  hybrid+rerank100  same reranker over the hybrid top-100 pool (pool recall@100 = 0.57 vs 0.31 at 50)
  rw1+bge-m3        dense retrieval on one Sonnet-5-rewritten query (scripts/rewrite_queries.py)
  rw1+hybrid+rerank100   rewritten query -> hybrid top-100 -> reranker
  rw3+hybrid+rerank100   three rewritten queries -> RRF over 6 lists -> top-100 -> reranker

Outputs: outputs/retriever_recall.csv, outputs/retriever_recall_per_criterion.csv,
         outputs/fig_retriever_recall.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import OUT, ROOT, cases, contexts, norm, verdicts  # noqa: E402
from clinical_kb_grounding.retrieval.bm25 import BM25Retriever  # noqa: E402
from clinical_kb_grounding.retrieval.dense import DenseRetriever, build_retrieval_query  # noqa: E402
from clinical_kb_grounding.reranking import CrossEncoderReranker  # noqa: E402

IDX = ROOT / "data/processed/indexes"
KS = [3, 5, 10]
CONFIGS = ["bge-m3", "medcpt", "bm25", "hybrid", "hybrid+rerank", "hybrid+rerank100",
           "rw1+bge-m3", "rw1+hybrid+rerank100", "rw3+hybrid+rerank100"]
REWRITES = ROOT / "results_v2/phase2/query_rewrites/queries.jsonl"


def rrf(lists: list[list[str]], k_rrf: int = 60) -> list[str]:
    score: dict[str, float] = {}
    for lst in lists:
        for rank, pid in enumerate(lst):
            score[pid] = score.get(pid, 0.0) + 1.0 / (k_rrf + rank + 1)
    return [pid for pid, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))]


def gold_targets(gold_path: Path | None) -> pd.DataFrame:
    """(question_id, item_id, quote_norm) for SUPPORTED criteria."""
    if gold_path is None:
        v = verdicts()
        return v[v.verdict == "SUPPORTED"][["question_id", "item_id", "quote_norm"]].reset_index(drop=True)
    rows = [json.loads(l) for l in gold_path.read_text().splitlines() if l.strip()]
    return pd.DataFrame([{"question_id": r["question_id"], "item_id": r["item_id"],
                          "quote_norm": norm(r["span"])[:160]} for r in rows if r.get("accepted", True)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=None, help="2.1 gold_passages.jsonl (default: audit quotes)")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--tag", default="audit_quotes")
    ap.add_argument("--use-cache", action="store_true", help="reuse outputs/retriever_rankings.json")
    args = ap.parse_args()
    cfgs = args.configs.split(",")
    OUT.mkdir(exist_ok=True)

    qs = [(c, q) for c in cases() if int(c["id"].split("-")[1]) <= 20 for q in c["questions"]]
    queries = {q["id"]: build_retrieval_query(c["vignette"], q["text"]) for c, q in qs}
    gold = gold_targets(args.gold)
    print(f"{len(qs)} questions, {len(gold)} gold criteria ({args.tag})", flush=True)

    # macOS: loading a torch model after faiss has been imported segfaults
    # (duplicate OpenMP runtimes), so every torch model is loaded first and the
    # MedCPT retriever is handed its encoder instead of lazy-loading it.
    hf_tok = hf_model = rr = st_model = None
    need_rw = any(c.startswith("rw") for c in cfgs)
    if need_rw and not (args.use_cache and (OUT / "retriever_rankings.json").exists()):
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer("BAAI/bge-m3")
    if "medcpt" in cfgs and not (args.use_cache and (OUT / "retriever_rankings.json").exists()):
        from transformers import AutoModel, AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
        hf_model = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder"); hf_model.eval()
    if any("rerank" in c for c in cfgs) and not (args.use_cache and (OUT / "retriever_rankings.json").exists()):
        rr = CrossEncoderReranker()
    print("torch models loaded", flush=True)

    bge = DenseRetriever("bge-m3", local_index_dir=IDX / "bge-m3")
    if st_model is not None:
        bge._st_model = st_model
    passages = bge.passages
    by_id = {p.id: p for p in passages}
    chunk_norm = {p.id: norm(p.text) for p in passages}
    src_of_q = {r.question_id: r.sources[0] for r in contexts()[contexts().arm == "oracle"].itertuples()}
    print(f"{len(passages)} chunks", flush=True)

    # gold chunk ids per criterion (a quote can sit in two overlapping chunks)
    gold["gold_chunks"] = [[pid for pid, t in chunk_norm.items() if qn and qn in t] for qn in gold.quote_norm]
    n_unlocated = int((gold.gold_chunks.str.len() == 0).sum())
    print(f"gold quotes located in corpus: {len(gold) - n_unlocated}/{len(gold)}", flush=True)

    ranked: dict[str, dict[str, list[str]]] = {c: {} for c in cfgs}
    t0 = time.time()
    # Rankings are gold-independent, so cache them: rescoring against a new
    # gold set (e.g. 2.1's Sonnet spans) then costs seconds, not a rerank pass.
    cache_path = OUT / "retriever_rankings.json"
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if args.use_cache and all(c in cached for c in cfgs):
        ranked = {c: cached[c] for c in cfgs}
        cfgs_to_run: list[str] = []
        print("rankings loaded from cache", flush=True)
    else:
        cfgs_to_run = cfgs
    need_hybrid = any(c.startswith("hybrid") for c in cfgs_to_run)
    cfgs, cfgs_all = cfgs_to_run, cfgs
    if "bge-m3" in cfgs or need_hybrid:
        for qid, qtext in queries.items():
            ranked.setdefault("bge-m3", {})[qid] = [p.id for p in bge.retrieve(qtext, k=100)]
        print(f"bge-m3 done ({time.time() - t0:.0f}s, cache hits {bge.cache_stats['hits']})", flush=True)
    if "medcpt" in cfgs:
        med = DenseRetriever("medcpt", local_index_dir=IDX / "medcpt", load_query_cache=False)
        med._hf_tokenizer, med._hf_model = hf_tok, hf_model
        for qid, qtext in queries.items():
            ranked["medcpt"][qid] = [p.id for p in med.retrieve(qtext, k=100)]
        print(f"medcpt done ({time.time() - t0:.0f}s)", flush=True)
    if "bm25" in cfgs or need_hybrid:
        bm = BM25Retriever(); bm.index(passages)
        for qid, qtext in queries.items():
            ranked.setdefault("bm25", {})[qid] = [p.id for p in bm.retrieve(qtext, k=100)]
        print(f"bm25 done ({time.time() - t0:.0f}s)", flush=True)
    if need_hybrid:
        for qid in queries:
            ranked.setdefault("hybrid", {})[qid] = rrf([ranked["bm25"][qid], ranked["bge-m3"][qid]])
        print(f"hybrid done ({time.time() - t0:.0f}s)", flush=True)
    if any(c.startswith("rw") for c in cfgs):
        rw = {json.loads(l)["question_id"]: json.loads(l) for l in REWRITES.read_text().splitlines() if l.strip()}
        if "bm25" not in ranked:
            bm = BM25Retriever(); bm.index(passages)
        for qid in queries:
            q1, q3 = rw[qid]["single"], rw[qid]["multi"]
            b1 = [p.id for p in bge.retrieve(q1, k=100)]
            if "rw1+bge-m3" in cfgs:
                ranked["rw1+bge-m3"][qid] = b1
            if "rw1+hybrid+rerank100" in cfgs:
                ranked.setdefault("rw1+hybrid", {})[qid] = rrf([[p.id for p in bm.retrieve(q1, k=100)], b1])
            if "rw3+hybrid+rerank100" in cfgs:
                lists = []
                for q in q3:
                    lists.append([p.id for p in bm.retrieve(q, k=100)]); lists.append([p.id for p in bge.retrieve(q, k=100)])
                ranked.setdefault("rw3+hybrid", {})[qid] = rrf(lists)
        print(f"rewritten-query rankings done ({time.time() - t0:.0f}s)", flush=True)
    for cfg, pool, base in [("hybrid+rerank", 50, "hybrid"), ("hybrid+rerank100", 100, "hybrid"),
                            ("rw1+hybrid+rerank100", 100, "rw1+hybrid"), ("rw3+hybrid+rerank100", 100, "rw3+hybrid")]:
        if cfg not in cfgs:
            continue
        for i, (qid, qtext) in enumerate(queries.items()):
            cand = [by_id[pid] for pid in ranked[base][qid][:pool]]
            ranked[cfg][qid] = [p.id for p in rr.rank(qtext, cand, k=10)]
            if (i + 1) % 20 == 0:
                print(f"  rerank{pool} {i + 1}/{len(queries)} ({time.time() - t0:.0f}s)", flush=True)
        print(f"{cfg} done ({time.time() - t0:.0f}s)", flush=True)

    # sanity: production bge-m3 top-10 must equal the stored relevant-arm contexts
    if "bge-m3" in cfgs:
        stored = contexts(); stored = stored[(stored.arm == "relevant") & (stored.k == 10)].set_index("question_id")
        mism = sum(1 for qid in queries if ranked["bge-m3"][qid][:10] != stored.loc[qid, "chunk_ids"])
        print(f"bge-m3 top-10 vs stored relevant k=10 contexts: {len(queries) - mism}/{len(queries)} identical", flush=True)

    if cfgs:
        cached.update({c: ranked[c] for c in cfgs})
        cache_path.write_text(json.dumps(cached))
    cfgs = cfgs_all
    rows = []
    for cfg in cfgs:
        for g in gold.itertuples():
            top = ranked[cfg][g.question_id]
            for k in KS:
                topk = top[:k]
                rows.append({"config": cfg, "k": k, "question_id": g.question_id, "item_id": g.item_id,
                             "hit": int(any(pid in topk for pid in g.gold_chunks)),
                             "doc_hit": int(any(by_id[pid].source == src_of_q[g.question_id] for pid in topk)),
                             "rank": next((r + 1 for r, pid in enumerate(top) if pid in g.gold_chunks), None)})
    per = pd.DataFrame(rows)
    per.to_csv(OUT / f"retriever_recall_per_criterion_{args.tag}.csv", index=False)
    summ = per.groupby(["config", "k"]).agg(n_criteria=("hit", "size"), criterion_recall=("hit", "mean"),
                                            doc_recall=("doc_hit", "mean")).reset_index()
    qany = per.groupby(["config", "k", "question_id"]).hit.max().groupby(["config", "k"]).mean().rename("questions_any_hit").reset_index()
    summ = summ.merge(qany, on=["config", "k"])
    summ["gold_tag"] = args.tag
    summ = summ.round(3)
    prev = OUT / f"retriever_recall_{args.tag}.csv"
    if prev.exists():
        old_ = pd.read_csv(prev); summ = pd.concat([old_[~old_.config.isin(cfgs)], summ], ignore_index=True)
    prevp = OUT / f"retriever_recall_per_criterion_{args.tag}.csv"
    if prevp.exists():
        oldp = pd.read_csv(prevp); per = pd.concat([oldp[~oldp.config.isin(cfgs)], per], ignore_index=True)
        per.to_csv(prevp, index=False)
    cfgs = [c for c in CONFIGS if c in set(summ.config)]
    summ.to_csv(OUT / f"retriever_recall_{args.tag}.csv", index=False)
    if args.tag == "audit_quotes":
        summ.to_csv(OUT / "retriever_recall.csv", index=False)
    print(summ.pivot(index="config", columns="k", values="criterion_recall").loc[cfgs].to_string())
    best = summ[summ.k == 5].sort_values("criterion_recall", ascending=False).iloc[0]
    print(f"\nbest at k=5: {best.config} (criterion recall {best.criterion_recall:.3f})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(cfgs)); w = 0.26
    for j, k in enumerate(KS):
        s = summ[summ.k == k].set_index("config").loc[cfgs]
        ax.bar(x + (j - 1) * w, s.criterion_recall, width=w, label=f"k={k}")
    ax.set_xticks(x); ax.set_xticklabels(cfgs, fontsize=8); ax.set_ylabel("criterion-level recall of gold passage")
    ax.set_title(f"Retriever comparison, {len(gold)} SUPPORTED criteria, gold = {args.tag}", fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / f"fig_retriever_recall_{args.tag}.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
