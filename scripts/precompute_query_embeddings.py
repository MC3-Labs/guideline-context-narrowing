"""Precompute query embeddings for the fixed AMEGA question set.

The questions never change across arms, models or k values, so encoding them
live on every run wastes time and — more importantly — forces a multi-GB query
encoder to stay resident alongside the FAISS index. Running this once writes a
query_cache.npz next to the index; DenseRetriever picks it up automatically and
then never loads the encoder at all.

Usage:
    python scripts/precompute_query_embeddings.py                    # bge-m3, upload to GCS
    python scripts/precompute_query_embeddings.py --embedder medcpt
    python scripts/precompute_query_embeddings.py --no-upload --out /tmp/query_cache.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BUCKET = "your-gcs-bucket"
DEFAULT_GCS_PROJECT = "your-gcp-project"
DEFAULT_CASES_BLOB = "llm_w_wo_kb/amega/cases.json"
DEFAULT_INDEX_PREFIX = "llm_w_wo_kb/indexes"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedder", default="bge-m3", choices=["bge-m3", "medcpt"])
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--gcs-project", default=DEFAULT_GCS_PROJECT)
    ap.add_argument("--cases-blob", default=DEFAULT_CASES_BLOB)
    ap.add_argument("--index-prefix", default=DEFAULT_INDEX_PREFIX)
    ap.add_argument("--cases-file", default=None,
                    help="Local cases JSON instead of pulling from GCS.")
    ap.add_argument("--out", default=None, help="Also write the .npz here.")
    ap.add_argument("--upload", action="store_true", default=True)
    ap.add_argument("--no-upload", dest="upload", action="store_false")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    import numpy as np

    from clinical_kb_grounding.retrieval.dense import (
        EMBEDDER_CONFIGS,
        QUERY_CACHE_FILENAME,
        build_retrieval_query,
        dump_query_cache_bytes,
        query_cache_key,
    )

    # ── Collect the question set ──────────────────────────────────────────────
    if args.cases_file:
        cases = json.loads(Path(args.cases_file).read_text())
    else:
        from clinical_kb_grounding.storage import gcs_client, read_gcs_bytes

        gcs = gcs_client(project=args.gcs_project)
        cases = json.loads(
            read_gcs_bytes(gcs, args.bucket, args.cases_blob).decode("utf-8")
        )

    # Must build queries exactly the way the runner does — the cache is keyed
    # on the query string, so any divergence turns every lookup into a miss
    # and silently reloads the encoder at run time.
    texts: list[str] = []
    seen: set[str] = set()
    for case in cases:
        for q in case["questions"]:
            rq = build_retrieval_query(case["vignette"], q["text"])
            key = query_cache_key(rq)
            if key not in seen:
                seen.add(key)
                texts.append(rq)
    print(f"{len(cases)} cases -> {len(texts)} unique retrieval queries to encode "
          f"with {args.embedder}", flush=True)

    # ── Encode ────────────────────────────────────────────────────────────────
    cfg = EMBEDDER_CONFIGS[args.embedder]
    model_name = cfg["query_model"]
    print(f"Loading {model_name} ...", flush=True)

    if cfg["use_sentence_transformers"]:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        vecs = model.encode(texts, normalize_embeddings=True,
                            batch_size=args.batch_size, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype=np.float32)
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()
        out = []
        for i in range(0, len(texts), args.batch_size):
            batch = texts[i:i + args.batch_size]
            enc = tok(batch, truncation=True, padding=True,
                      return_tensors="pt", max_length=512)
            with torch.no_grad():
                hidden = model(**enc).last_hidden_state[:, 0, :]
            hidden = torch.nn.functional.normalize(hidden, dim=-1)
            out.append(hidden.cpu().numpy().astype(np.float32))
        vecs = np.vstack(out)

    print(f"Encoded {vecs.shape[0]} queries, dim={vecs.shape[1]}", flush=True)

    cache = {query_cache_key(t): v for t, v in zip(texts, vecs)}
    blob = dump_query_cache_bytes(cache)
    print(f"Cache size: {len(blob) / 1024:.0f} KiB", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_bytes(blob)
        print(f"Wrote {args.out}")

    if args.upload:
        from clinical_kb_grounding.storage import gcs_client, upload_gcs_bytes

        gcs = gcs_client(project=args.gcs_project)
        dest = f"{args.index_prefix}/{args.embedder}/{QUERY_CACHE_FILENAME}"
        upload_gcs_bytes(gcs, args.bucket, dest, blob, "application/octet-stream")
        print(f"Uploaded to gs://{args.bucket}/{dest}")
        print("DenseRetriever will now pick this up automatically and skip "
              "loading the query encoder.")


if __name__ == "__main__":
    main()
