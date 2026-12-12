"""Tiny BM25 smoke test."""
from clinical_kb_grounding.retrieval.bm25 import BM25Retriever
from clinical_kb_grounding.schemas import Passage


def test_bm25_retrieves_expected_passage():
    passages = [
        Passage(id="p1", source="ACC/AHA AFib 2023", text="Apixaban dosing for atrial fibrillation: 5 mg twice daily."),
        Passage(id="p2", source="ACC/AHA HF 2022", text="Sacubitril-valsartan is recommended in HFrEF."),
        Passage(id="p3", source="ESC STEMI 2023", text="Primary PCI within 90 minutes of first medical contact."),
    ]
    r = BM25Retriever()
    r.index(passages)
    top = r.retrieve("dosing of apixaban in atrial fibrillation", k=1)
    assert top[0].id == "p1"


def test_distractor_excludes_oracle_topic():
    from clinical_kb_grounding.retrieval.selectors import distractor_context
    from clinical_kb_grounding.schemas import Question

    passages = [
        Passage(id="p1", source="x", text="afib stuff", topic_tags=["afib"]),
        Passage(id="p2", source="x", text="hf stuff", topic_tags=["heart_failure"]),
        Passage(id="p3", source="x", text="stemi stuff", topic_tags=["stemi"]),
        Passage(id="p4", source="x", text="more hf", topic_tags=["heart_failure"]),
        Passage(id="p5", source="x", text="bradycardia", topic_tags=["brady"]),
        Passage(id="p6", source="x", text="hypertension", topic_tags=["htn"]),
    ]
    q = Question(id="q1", case_id="c1", text="AFib management?", oracle_passage_ids=["p1"])
    got = distractor_context(q, passages, k=3)
    assert all("afib" not in p.topic_tags for p in got)
    assert all(p.id != "p1" for p in got)


def test_load_passages_accepts_raw_dense_chunks(tmp_path):
    import json

    from clinical_kb_grounding.data import load_passages

    path = tmp_path / "chunks.jsonl"
    path.write_text(
        json.dumps(
            {
                "chunk_id": "chunk-1",
                "pdf": "case06_esc_hypertension_2024.pdf",
                "page": 3,
                "text": "Hypertension guidance.",
            }
        )
    )
    passage = load_passages(path)[0]
    assert passage.id == "chunk-1"
    assert passage.topic_tags == ["case06_esc_hypertension_2024"]

    from clinical_kb_grounding.data import parse_passages_jsonl

    in_memory = parse_passages_jsonl(path.read_text(), source="gs://test/chunks.jsonl")
    assert in_memory == [passage]
