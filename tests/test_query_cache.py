"""Query embedding cache: serialisation, key stability, and the guarantee that
a covering cache means the encoder is never loaded."""
from __future__ import annotations

import numpy as np
import pytest

from clinical_kb_grounding.retrieval.dense import (
    dump_query_cache_bytes,
    load_query_cache_bytes,
    query_cache_key,
)


def test_key_is_stable_and_whitespace_normalised():
    a = query_cache_key("What is the management?")
    assert a == query_cache_key("What is the management?")
    # trivial formatting differences still hit the cache
    assert a == query_cache_key("  What  is the   management?  ")
    assert a == query_cache_key("What is the\nmanagement?")
    assert a != query_cache_key("What is the diagnosis?")


def test_roundtrip_preserves_vectors_exactly():
    rng = np.random.default_rng(0)
    cache = {query_cache_key(f"q{i}"): rng.random(8).astype(np.float32) for i in range(20)}
    restored, probe = load_query_cache_bytes(dump_query_cache_bytes(cache))
    assert set(restored) == set(cache)
    assert probe is not None
    for k in cache:
        np.testing.assert_array_equal(restored[k], cache[k])


def test_roundtrip_is_float32():
    cache = {query_cache_key("x"): np.array([1.0, 2.0, 3.0], dtype=np.float64)}
    restored, _ = load_query_cache_bytes(dump_query_cache_bytes(cache))
    assert restored[query_cache_key("x")].dtype == np.float32


class _FakeIndex:
    ntotal = 3
    d = 4

    def search(self, vec, k):
        assert vec.shape == (1, self.d), f"expected a single {self.d}-d query, got {vec.shape}"
        n = min(k, self.ntotal)
        return np.zeros((1, n), dtype=np.float32), np.arange(n).reshape(1, n)


def _retriever_with_cache(monkeypatch, cache):
    """Build a DenseRetriever without touching GCS, faiss, or any model."""
    from clinical_kb_grounding.retrieval import dense
    from clinical_kb_grounding.schemas import Passage

    r = dense.DenseRetriever.__new__(dense.DenseRetriever)
    r.embedder = "bge-m3"
    r._use_st = True
    r._query_model_name = "BAAI/bge-m3"
    r._st_model = None
    r._hf_tokenizer = None
    r._hf_model = None
    r._query_cache = cache
    r._cache_hits = 0
    r._cache_misses = 0
    r._chunks = [{"pdf": "a.pdf"}, {"pdf": "b.pdf"}, {"pdf": "c.pdf"}]
    r._passages = [Passage(id=str(i), source="s", text="t") for i in range(3)]
    r._index = _FakeIndex()

    def _boom():
        raise AssertionError("encoder was loaded despite a cache hit")

    monkeypatch.setattr(r, "_ensure_model", _boom)
    return r


def test_cache_hit_never_loads_the_encoder(monkeypatch):
    q = "What is the recommended management?"
    vec = np.ones(4, dtype=np.float32)
    r = _retriever_with_cache(monkeypatch, {query_cache_key(q): vec})

    # _ensure_model is rigged to raise; retrieval must still succeed.
    out = r.retrieve(q, k=2)
    assert len(out) == 2
    assert not r.model_is_loaded
    assert r.query_cache_size == 1


def test_cache_miss_falls_through_to_the_encoder(monkeypatch):
    from clinical_kb_grounding.retrieval import dense
    from clinical_kb_grounding.schemas import Passage

    r = dense.DenseRetriever.__new__(dense.DenseRetriever)
    r.embedder = "bge-m3"
    r._use_st = True
    r._query_model_name = "BAAI/bge-m3"
    r._st_model = None
    r._hf_tokenizer = None
    r._hf_model = None
    r._query_cache = {}
    r._cache_hits = 0
    r._cache_misses = 0
    r._chunks = [{"pdf": "a.pdf"}]
    r._passages = [Passage(id="0", source="s", text="t")]
    r._index = _FakeIndex()

    called = {"n": 0}

    def _fake_ensure():
        called["n"] += 1
        r._st_model = object()

    monkeypatch.setattr(r, "_ensure_model", _fake_ensure)
    monkeypatch.setattr(dense, "_encode_bge", lambda m, t: np.ones((1, 4), dtype=np.float32))

    r.retrieve("an uncached question", k=1)
    assert called["n"] == 1, "encoder should be loaded on a cache miss"


def test_cached_vector_is_reshaped_to_batch_of_one(monkeypatch):
    q = "q"
    r = _retriever_with_cache(monkeypatch, {query_cache_key(q): np.ones(4, dtype=np.float32)})
    # _FakeIndex.search asserts the (1, d) shape; a flat vector would fail here.
    r.retrieve(q, k=1)


def test_retrieval_query_includes_the_vignette():
    from clinical_kb_grounding.retrieval.dense import build_retrieval_query

    q = build_retrieval_query("A 35-year-old male with elevated BP.", "What is the diagnosis?")
    assert "35-year-old" in q, "vignette must be part of the retrieval query"
    assert "What is the diagnosis?" in q
    # Generic template questions are identical across cases; the vignette is
    # the only thing that distinguishes them.
    a = build_retrieval_query("Case A: hypertension.", "What is your primary working diagnosis?")
    b = build_retrieval_query("Case B: cirrhosis.", "What is your primary working diagnosis?")
    assert a != b
    assert query_cache_key(a) != query_cache_key(b)


def test_runner_and_precompute_build_identical_queries():
    """The query cache is keyed on the query string. If the runner and the
    precompute script ever construct queries differently, every lookup misses
    and the encoder silently reloads — reintroducing the OOM this cache exists
    to prevent. Both must go through build_retrieval_query()."""
    import inspect
    from pathlib import Path

    from clinical_kb_grounding.retrieval import dense

    root = Path(inspect.getfile(dense)).resolve().parents[3]
    runner = (root / "scripts" / "run_full_amega.py").read_text()
    precompute = (root / "scripts" / "precompute_query_embeddings.py").read_text()

    for name, src in [("run_full_amega.py", runner),
                      ("precompute_query_embeddings.py", precompute)]:
        assert "build_retrieval_query(" in src, f"{name} must build queries via build_retrieval_query()"

    # The runner must not retrieve on bare question text.
    assert "retriever.retrieve(question.text" not in runner
    assert "question.text, k" not in runner


def test_cache_records_a_format_probe():
    from clinical_kb_grounding.retrieval.dense import (
        dump_query_cache_bytes,
        load_query_cache_bytes,
        query_format_probe,
    )

    cache = {query_cache_key("q"): np.ones(3, dtype=np.float32)}
    _, probe = load_query_cache_bytes(dump_query_cache_bytes(cache))
    assert probe == query_format_probe()


def test_drift_in_query_construction_is_detected_not_silent(monkeypatch, tmp_path):
    """If build_retrieval_query() changes, a cache written with the old
    construction must be rejected loudly. The silent failure it replaces is a
    100%% miss rate, which reads as a slow run while the 2.2GB encoder loads."""
    from clinical_kb_grounding.retrieval import dense

    cache = {query_cache_key("anything"): np.ones(3, dtype=np.float32)}
    (tmp_path / dense.QUERY_CACHE_FILENAME).write_bytes(dump_query_cache_bytes(cache))

    r = dense.DenseRetriever.__new__(dense.DenseRetriever)
    r.embedder = "bge-m3"

    # Cache written with the CURRENT construction loads fine.
    loaded = r._try_load_query_cache(tmp_path, "b", "p", "proj")
    assert len(loaded) == 1

    # Now simulate the construction changing underneath it.
    monkeypatch.setattr(dense, "build_retrieval_query",
                        lambda v, q: f"CHANGED::{v}||{q}")
    with pytest.warns(RuntimeWarning, match="different query construction"):
        loaded = r._try_load_query_cache(tmp_path, "b", "p", "proj")
    assert loaded == {}, "a stale cache must be discarded, not used"


def test_cache_coverage_reports_fraction_present():
    from clinical_kb_grounding.retrieval import dense

    r = dense.DenseRetriever.__new__(dense.DenseRetriever)
    r._query_cache = {query_cache_key("a"): np.ones(3, dtype=np.float32),
                      query_cache_key("b"): np.ones(3, dtype=np.float32)}
    assert r.cache_coverage(["a", "b"]) == 1.0
    assert r.cache_coverage(["a", "b", "c", "d"]) == 0.5
    assert r.cache_coverage([]) == 1.0


def test_hit_and_miss_counters(monkeypatch):
    q = "cached question"
    r = _retriever_with_cache(monkeypatch, {query_cache_key(q): np.ones(4, dtype=np.float32)})
    r.retrieve(q, k=1)
    r.retrieve(q, k=1)
    st = r.cache_stats
    assert st["hits"] == 2 and st["misses"] == 0 and st["hit_rate"] == 1.0
