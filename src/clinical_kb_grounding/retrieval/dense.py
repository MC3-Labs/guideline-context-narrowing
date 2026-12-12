"""Dense FAISS retrievers backed by pre-built GCS indexes.

Two encoders are supported:
  - bge-m3   : BAAI/bge-m3  (1024-d, SentenceTransformer)
  - medcpt   : ncbi/MedCPT-Query-Encoder at query time (768-d, HuggingFace)

The FAISS index and accompanying chunks.jsonl are expected at:
  gs://<bucket>/<index_prefix>/<embedder>/{faiss.index, chunks.jsonl}

chunks.jsonl has one JSON object per line with at minimum:
  {"chunk_id": str, "pdf": str, "page": int, "text": str}

This module satisfies the Retriever Protocol from .base so it can be dropped
into any arm that currently accepts a BM25Retriever.
"""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..schemas import Passage

if TYPE_CHECKING:
    import faiss as faiss_module
    from sentence_transformers import SentenceTransformer

# ── GCS defaults ─────────────────────────────────────────────────────────────

DEFAULT_BUCKET = "your-gcs-bucket"
DEFAULT_INDEX_PREFIX = "llm_w_wo_kb/indexes"
DEFAULT_GCS_PROJECT = "your-gcp-project"

# ── Case → PDF mapping (all 24 AMEGA cases) ───────────────────────────────────

CASE_TO_PDF: dict[str, str] = {
    "1": "case01_esmo_early_breast_cancer_2024.pdf",
    "2": "case02_esmo_nsclc_2023.pdf",
    "3": "case03_eau_prostate_cancer_2024.pdf",
    "4": "case04_esmo_colon_cancer_2020.pdf",
    "5": "case05_eau_renal_cell_carcinoma_2024.pdf",
    "6": "case06_esc_hypertension_2024.pdf",
    "7": "case07_esc_chronic_coronary_syndromes_2024.pdf",
    "8": "case08_esc_acs_2023.pdf",
    "9": "case09_esc_heart_failure_2021.pdf",
    "10": "case10_wao_anaphylaxis_2020.pdf",
    "11": "case11_gina_asthma_2024.pdf",
    "12": "case12_gold_copd_2024.pdf",
    "13": "case13_easl_decompensated_cirrhosis_2018.pdf",
    "14": "case14_kdigo_aki_2012.pdf",
    "15": "case15_kdigo_ckd_2024.pdf",
    "16": "case16_ada_standards_of_care_2024.pdf",
    "17": "case17_wses_appendicitis_2020.pdf",
    "18": "case18_aha_stroke_2019.pdf",
    "19": "case19_dhhs_hiv_2024.pdf",
    "20": "case20_apa_depression_2019.pdf",
    "21": "case21_23_aasld_hcc_2023.pdf",
    "22": "case22_aasld_ascites_sbp_hrs_2021.pdf",
    "23": "case21_23_aasld_hcc_2023.pdf",
    "24": "case24_aasld_cirrhosis_nutrition_2021.pdf",
}


def normalize_case_id(case_id: str | int) -> str:
    """Extract the bare AMEGA case number from any of the id spellings in use.

    Handles "amega-6" (what prepare_amega.py emits), "case_06", "06", and 6.
    Takes the last digit run so a prefix containing digits can't shadow the
    real case number.
    """
    matches = re.findall(r"\d+", str(case_id))
    if not matches:
        raise ValueError(f"Could not extract a case number from case_id {case_id!r}")
    return str(int(matches[-1]))


def case_to_pdf(case_id: str | int) -> str:
    """Map a case id to its source guideline PDF.

    Raises on an unmapped case rather than fabricating a filename. A bogus
    filename does not fail loudly downstream — it silently empties the oracle
    arm (nothing matches include_pdf) and un-filters the irrelevant arm
    (nothing matches exclude_pdf), collapsing the 4-arm design to 2.
    """
    n = normalize_case_id(case_id)
    if n not in CASE_TO_PDF:
        raise KeyError(
            f"No guideline PDF mapped for case_id {case_id!r} (normalized to {n!r}). "
            f"Known cases: {sorted(CASE_TO_PDF, key=int)}"
        )
    return CASE_TO_PDF[n]


# ── Query embedding cache ─────────────────────────────────────────────────────
#
# The question set for a study run is fixed, so every query embedding is
# recomputed identically on every run, model, arm and k value — while forcing a
# multi-GB encoder to stay resident. Precomputing them once (see
# scripts/precompute_query_embeddings.py) lets DenseRetriever skip loading the
# encoder entirely.

QUERY_CACHE_FILENAME = "query_cache.npz"


def build_retrieval_query(vignette: str, question_text: str) -> str:
    """The text used as the retrieval query for a (case, question) pair.

    The case vignette is prepended because AMEGA's first three questions per
    case are byte-identical templates that never name the condition
    ("Based on the patient's presentation, what is your primary working
    diagnosis?"). Retrieving on those alone matches generic clinical
    boilerplate: measured recall@5 for the case's own guideline is 29% for
    q1-q3 on question text alone, rising to 56% once the vignette is included
    (65% -> 75% across all questions). The vignette is already in the prompt
    the model sees; it was only missing from the retrieval query.

    Both the runner and scripts/precompute_query_embeddings.py must build
    queries through this function — the query cache is keyed on the exact
    query string, so any divergence silently turns every lookup into a miss.
    """
    return f"{vignette}\n\n{question_text}"


def query_cache_key(text: str) -> str:
    """Stable key for a query string. Whitespace-normalised so trivial
    formatting differences still hit the cache."""
    normalised = " ".join(text.split())
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


# A fixed (vignette, question) pair used only as a drift canary. The exact
# text is irrelevant — what matters is that a cache records the query string
# build_retrieval_query() produced for it at write time, so a reader can
# detect that the construction has since changed.
_PROBE_VIGNETTE = "PROBE vignette: a 40-year-old patient with a representative presentation."
_PROBE_QUESTION = "PROBE question: what is the recommended management?"


def query_format_probe() -> str:
    """Canary string for the current query construction."""
    return build_retrieval_query(_PROBE_VIGNETTE, _PROBE_QUESTION)


def dump_query_cache_bytes(cache: dict[str, np.ndarray]) -> bytes:
    """Serialise {key: vector} to .npz bytes, stamped with a format probe.

    The probe lets a reader detect that build_retrieval_query() has changed
    since the cache was written. Without it, drift shows up only as a 100%
    miss rate, which looks like a slow run rather than a stale artefact.
    """
    import io

    keys = sorted(cache)
    vecs = np.stack([np.asarray(cache[k], dtype=np.float32).ravel() for k in keys])
    buf = io.BytesIO()
    np.savez_compressed(
        buf, keys=np.array(keys), vecs=vecs, probe=np.array([query_format_probe()])
    )
    return buf.getvalue()


def load_query_cache_bytes(raw: bytes) -> tuple[dict[str, np.ndarray], str | None]:
    """Inverse of dump_query_cache_bytes. Returns (cache, probe).

    probe is None for caches written before probes existed.
    """
    import io

    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        cache = {str(k): v for k, v in zip(z["keys"], z["vecs"])}
        probe = str(z["probe"][0]) if "probe" in z.files else None
    return cache, probe


# ── Encoder configurations ────────────────────────────────────────────────────

EMBEDDER_CONFIGS = {
    "bge-m3": {
        "query_model": "BAAI/bge-m3",
        "use_sentence_transformers": True,
    },
    "medcpt": {
        "query_model": "ncbi/MedCPT-Query-Encoder",
        "use_sentence_transformers": False,
    },
}


def _pdf_to_source(pdf: str) -> str:
    """Convert a PDF filename to a human-readable source label."""
    stem = re.sub(r"\.pdf$", "", pdf)
    # "case06_esc_hypertension_2024" → "ESC Hypertension 2024"
    parts = stem.split("_")
    non_case = [p for p in parts if not re.match(r"case\d+", p)]
    return " ".join(p.upper() if len(p) <= 5 else p.capitalize() for p in non_case)


def chunk_to_passage(chunk: dict, idx: int) -> Passage:
    pdf = chunk.get("pdf", "")
    return Passage(
        id=str(chunk.get("chunk_id", idx)),
        source=_pdf_to_source(pdf),
        section=chunk.get("section"),
        text=chunk.get("text", ""),
        year=chunk.get("year"),
        topic_tags=[re.sub(r"\.pdf$", "", pdf)] if pdf else [],
    )


# ── Encoding helpers ──────────────────────────────────────────────────────────


def _encode_bge(model: "SentenceTransformer", texts: list[str]) -> np.ndarray:
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(vecs, dtype=np.float32)


def _encode_medcpt(tokenizer, model, texts: list[str]) -> np.ndarray:
    import torch

    encoded = tokenizer(
        texts, truncation=True, padding=True, return_tensors="pt", max_length=512
    )
    with torch.no_grad():
        outputs = model(**encoded)
    vecs = outputs.last_hidden_state[:, 0, :]
    vecs = torch.nn.functional.normalize(vecs, dim=-1)
    return vecs.cpu().numpy().astype(np.float32)


# ── Retriever class ───────────────────────────────────────────────────────────


class DenseRetriever:
    """FAISS-based dense retriever satisfying the Retriever Protocol.

    Parameters
    ----------
    embedder:
        "bge-m3" or "medcpt".
    bucket / index_prefix / gcs_project:
        GCS coordinates for the pre-built index. Defaults match the your-gcs-bucket setup.
    local_index_dir:
        If provided, load from disk instead of GCS (useful for local testing).
    """

    def __init__(
        self,
        embedder: str,
        *,
        bucket: str = DEFAULT_BUCKET,
        index_prefix: str = DEFAULT_INDEX_PREFIX,
        gcs_project: str = DEFAULT_GCS_PROJECT,
        local_index_dir: str | Path | None = None,
        query_cache: dict[str, np.ndarray] | None = None,
        load_query_cache: bool = True,
    ) -> None:
        import faiss  # type: ignore[import]

        if embedder not in EMBEDDER_CONFIGS:
            raise ValueError(
                f"Unknown embedder: {embedder!r}. Choose from {sorted(EMBEDDER_CONFIGS)}"
            )

        self.embedder = embedder
        cfg = EMBEDDER_CONFIGS[embedder]
        self._use_st = cfg["use_sentence_transformers"]
        self._query_model_name = cfg["query_model"]

        if local_index_dir is not None:
            local_index_dir = Path(local_index_dir)
            chunks_bytes = (local_index_dir / "chunks.jsonl").read_bytes()
            faiss_bytes = (local_index_dir / "faiss.index").read_bytes()
        else:
            from ..storage import gcs_client, read_gcs_bytes

            gcs = gcs_client(project=gcs_project)
            prefix = f"{index_prefix}/{embedder}"
            chunks_bytes = read_gcs_bytes(gcs, bucket, f"{prefix}/chunks.jsonl")
            faiss_bytes = read_gcs_bytes(gcs, bucket, f"{prefix}/faiss.index")

        raw_chunks = [
            json.loads(line)
            for line in chunks_bytes.decode("utf-8").splitlines()
            if line.strip()
        ]
        self._chunks: list[dict] = raw_chunks
        self._passages: list[Passage] = [
            chunk_to_passage(c, i) for i, c in enumerate(raw_chunks)
        ]
        self._index: "faiss_module.Index" = faiss.deserialize_index(
            np.frombuffer(faiss_bytes, dtype=np.uint8)
        )

        # The query encoder is loaded LAZILY — see _ensure_model(). When a
        # precomputed query cache covers every query (the usual case for a
        # study run, where the question set is fixed), the model is never
        # loaded at all, which keeps peak memory to roughly the FAISS index
        # instead of index + a multi-GB encoder.
        self._st_model = None
        self._hf_tokenizer = None
        self._hf_model = None

        self._cache_hits = 0
        self._cache_misses = 0
        self._query_cache: dict[str, np.ndarray] = {}
        if query_cache is not None:
            self._query_cache = dict(query_cache)
        elif load_query_cache:
            self._query_cache = self._try_load_query_cache(
                local_index_dir, bucket, index_prefix, gcs_project
            )

    # ── Retriever Protocol ────────────────────────────────────────────────────

    def index(self, passages: list[Passage]) -> None:
        """No-op: DenseRetriever uses a pre-built GCS index."""

    def retrieve(self, query: str, k: int = 5) -> list[Passage]:
        """Retrieve top-k passages from the full index (Arm 2 / relevant arm)."""
        return self._retrieve_filtered(query, k, candidate_indices=None)

    # ── Extended API for arm-specific filtering ───────────────────────────────

    def retrieve_for_pdf(
        self, query: str, k: int, *, include_pdf: str | None = None, exclude_pdf: str | None = None
    ) -> list[Passage]:
        """Retrieve k passages filtered to/from a specific PDF.

        Use `include_pdf` for the oracle arm (chunks only from the case's PDF).
        Use `exclude_pdf` for the irrelevant arm (chunks from all other PDFs).
        """
        if include_pdf is not None:
            indices = [
                i for i, c in enumerate(self._chunks) if c.get("pdf") == include_pdf
            ]
        elif exclude_pdf is not None:
            indices = [
                i for i, c in enumerate(self._chunks) if c.get("pdf") != exclude_pdf
            ]
        else:
            indices = None
        return self._retrieve_filtered(query, k, candidate_indices=indices)

    @staticmethod
    def stitch(passages: list[Passage], target_chars: int = 4000) -> list[Passage]:
        """Reassemble contiguous chunks into sentence-complete blocks.

        The chunker emits a sliding window: 92% of chunks end mid-sentence, 17%
        begin mid-sentence, and adjacent chunks share ~150-190 characters. For
        the relevant/irrelevant arms that is unavoidable — those chunks arrive
        scattered from across the corpus and cannot be reassembled. For the
        oracle arm they are contiguous pieces of ONE document in known order, so
        the fragmentation is pure artefact: the model is handed shredded prose
        while the arm claims to represent "the model has the guideline".

        Overlap is removed by finding the longest suffix of A that prefixes B,
        then blocks are re-cut at sentence boundaries near `target_chars`. The
        [P#] envelope is deliberately preserved so the prompt keeps the same
        shape as the other arms — only the fragmentation changes, not the
        structure the model is asked to cite against.
        """
        if not passages:
            return []
        text = passages[0].text
        for nxt in passages[1:]:
            ov = 0
            for n in range(min(400, len(text), len(nxt.text)), 20, -1):
                if text[-n:] == nxt.text[:n]:
                    ov = n
                    break
            text += nxt.text[ov:]

        # Re-cut at sentence ends so no block starts or stops mid-thought.
        blocks: list[str] = []
        buf = ""
        for sent in re.split(r"(?<=[.!?])\s+", text):
            buf = f"{buf} {sent}".strip() if buf else sent
            if len(buf) >= target_chars:
                blocks.append(buf)
                buf = ""
        if buf.strip():
            blocks.append(buf.strip())

        src, yr, tags = passages[0].source, passages[0].year, passages[0].topic_tags
        return [
            Passage(id=f"{passages[0].id}-s{i}", source=src, section=None,
                    text=b, year=yr, topic_tags=tags)
            for i, b in enumerate(blocks)
        ]

    def oracle_document(
        self, query: str, max_chunks: int, *, pdf: str
    ) -> list[Passage]:
        """The case's guideline, in the document's own reading order.

        The oracle arm is meant to mean "the model has the right guideline",
        so the context should look like that document. Building it with plain
        top-k relevance search did not: measured on real oracle records, the
        delivered order had 53% inversions against document order (50% is a
        full shuffle), and only 52% of each document's chunk span survived the
        k cutoff — dropping sections out of the middle. The model was handed
        shuffled fragments with holes and asked to reason as if it had the
        guideline.

        Two changes:
          * Whole document when it fits the budget — no relevance filtering at
            all, so no holes. (Most guidelines fit: 5 of 8 sampled were 100%.)
          * When it does not fit, still select by relevance — the budget has to
            come from somewhere — but restore document order before returning,
            so what survives reads in sequence rather than by score.

        Chunk ids are contiguous per guideline and `self._chunks` is in
        document order, so index order *is* document order.
        """
        indices = [i for i, c in enumerate(self._chunks) if c.get("pdf") == pdf]
        if not indices:
            raise ValueError(
                f"No chunks found for pdf {pdf!r}. An empty oracle context silently "
                f"reduces the oracle arm to no_retrieval."
            )
        if len(indices) > max_chunks:
            keep = {p.id for p in self._retrieve_filtered(
                query, max_chunks, candidate_indices=indices
            )}
            indices = [i for i in indices if self._passages[i].id in keep]
        return [self._passages[i] for i in indices]

    # ── Internal ──────────────────────────────────────────────────────────────

    # ── Query cache / lazy encoder ────────────────────────────────────────────

    def _try_load_query_cache(
        self,
        local_index_dir: "Path | None",
        bucket: str,
        index_prefix: str,
        gcs_project: str,
    ) -> dict[str, np.ndarray]:
        """Load query_cache.npz from wherever the index came from, if present.

        Absence is not an error — it just means queries get encoded live.
        """
        try:
            if local_index_dir is not None:
                path = Path(local_index_dir) / QUERY_CACHE_FILENAME
                if not path.exists():
                    return {}
                raw = path.read_bytes()
            else:
                from ..storage import gcs_client, read_gcs_bytes

                gcs = gcs_client(project=gcs_project)
                raw = read_gcs_bytes(
                    gcs, bucket, f"{index_prefix}/{self.embedder}/{QUERY_CACHE_FILENAME}"
                )
            cache, probe = load_query_cache_bytes(raw)
        except Exception:
            # Any failure (missing blob, permissions, corrupt file) falls back
            # to live encoding rather than breaking the run.
            return {}

        expected = query_format_probe()
        if probe is not None and probe != expected:
            # build_retrieval_query() changed since this cache was written, so
            # every key in it is stale. Say so loudly: the symptom otherwise is
            # a 100% miss rate, which just looks like a slow run while the
            # encoder quietly loads.
            warnings.warn(
                f"Query cache for {self.embedder!r} was built with a different query "
                f"construction and is being ignored — every lookup would miss. "
                f"Regenerate it with:\n"
                f"    python scripts/precompute_query_embeddings.py --embedder {self.embedder}",
                RuntimeWarning,
                stacklevel=2,
            )
            return {}
        return cache

    def _ensure_model(self) -> None:
        """Load the query encoder on first cache miss."""
        if self._use_st:
            if self._st_model is not None:
                return
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self._query_model_name)
        else:
            if self._hf_model is not None:
                return
            from transformers import AutoModel, AutoTokenizer

            self._hf_tokenizer = AutoTokenizer.from_pretrained(self._query_model_name)
            self._hf_model = AutoModel.from_pretrained(self._query_model_name)
            self._hf_model.eval()  # type: ignore[union-attr]

    @property
    def query_cache_size(self) -> int:
        return len(self._query_cache)

    @property
    def cache_stats(self) -> dict[str, int | float]:
        total = self._cache_hits + self._cache_misses
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "hit_rate": (self._cache_hits / total) if total else 0.0,
        }

    def cache_coverage(self, queries: "list[str]") -> float:
        """Fraction of `queries` already in the cache — checkable before a run
        starts, so a stale cache surfaces before any API budget is spent."""
        if not queries:
            return 1.0
        present = sum(1 for q in queries if query_cache_key(q) in self._query_cache)
        return present / len(queries)

    @property
    def model_is_loaded(self) -> bool:
        return self._st_model is not None or self._hf_model is not None

    def _embed_query(self, query: str) -> np.ndarray:
        cached = self._query_cache.get(query_cache_key(query))
        if cached is not None:
            self._cache_hits += 1
            return cached.reshape(1, -1)

        self._cache_misses += 1
        self._ensure_model()
        if self._use_st:
            assert self._st_model is not None
            return _encode_bge(self._st_model, [query])
        else:
            return _encode_medcpt(self._hf_tokenizer, self._hf_model, [query])

    def _retrieve_filtered(
        self, query: str, k: int, *, candidate_indices: list[int] | None
    ) -> list[Passage]:
        query_vec = self._embed_query(query)

        if candidate_indices is None:
            # Full index search — fastest path
            search_k = min(k, self._index.ntotal)
            _, idxs = self._index.search(query_vec, search_k)
            result_passages = []
            for idx in idxs[0]:
                if 0 <= idx < len(self._passages):
                    result_passages.append(self._passages[idx])
                if len(result_passages) >= k:
                    break
            return result_passages

        # Filtered search: over-search then intersect
        cand_set = set(candidate_indices)
        search_k = min(max(k * 20, 200), self._index.ntotal)
        _, idxs = self._index.search(query_vec, search_k)

        result_passages = []
        seen_ids = set()
        for idx in idxs[0]:
            if idx in cand_set:
                p = self._passages[idx]
                if p.id not in seen_ids:
                    result_passages.append(p)
                    seen_ids.add(p.id)
                if len(result_passages) >= k:
                    return result_passages

        # Fallback: brute-force over remaining candidates
        if len(result_passages) < k and candidate_indices:
            cand_vecs = np.array(
                [self._index.reconstruct(i) for i in candidate_indices], dtype=np.float32
            )
            scores = (query_vec @ cand_vecs.T)[0]
            order = np.argsort(-scores)
            for rank in order:
                p = self._passages[candidate_indices[rank]]
                if p.id not in seen_ids:
                    result_passages.append(p)
                    seen_ids.add(p.id)
                if len(result_passages) >= k:
                    break

        return result_passages

    @property
    def passages(self) -> list[Passage]:
        """All indexed passages (useful for building oracle_passage_ids)."""
        return self._passages

    def passages_for_pdf(self, pdf: str) -> list[Passage]:
        """Return all passages whose source PDF matches."""
        return [
            self._passages[i]
            for i, c in enumerate(self._chunks)
            if c.get("pdf") == pdf
        ]
