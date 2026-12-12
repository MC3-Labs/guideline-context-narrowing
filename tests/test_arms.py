"""End-to-end dry-run: all 4 arms with a fake LLM client (no API calls)."""
from __future__ import annotations

from clinical_kb_grounding.arms import run_question
from clinical_kb_grounding.data import load_cases, load_passages
from clinical_kb_grounding.retrieval.bm25 import BM25Retriever
from clinical_kb_grounding.schemas import ModelResponse, Passage, Question


class _FakeClient:
    name = "fake:echo"

    def complete(self, system: str, user: str, **_) -> ModelResponse:
        return ModelResponse(model=self.name, answer=f"[echo] {user[:80]}")


def _toy_corpus() -> list[Passage]:
    return [
        Passage(id="afib-1", source="afib", text="apixaban 5 mg twice daily atrial fibrillation",
                topic_tags=["afib"]),
        Passage(id="hf-1", source="hf", text="HFrEF quadruple GDMT ARNI beta-blocker MRA SGLT2",
                topic_tags=["heart_failure"]),
        Passage(id="stemi-1", source="stemi", text="STEMI primary PCI door-to-balloon 90 minutes",
                topic_tags=["stemi"]),
        Passage(id="htn-1", source="htn", text="hypertension target 130/80 ACEi thiazide",
                topic_tags=["hypertension"]),
        Passage(id="ihd-1", source="ihd", text="chronic IHD aspirin statin beta-blocker",
                topic_tags=["chronic_cad"]),
        Passage(id="distract-1", source="x", text="appendicitis surgical management",
                topic_tags=["surgery"]),
        Passage(id="distract-2", source="x", text="copd inhaled steroid bronchodilator",
                topic_tags=["pulm"]),
    ]


def test_all_four_arms_produce_records():
    from clinical_kb_grounding.schemas import Case

    passages = _toy_corpus()
    retriever = BM25Retriever()
    retriever.index(passages)

    q = Question(
        id="q-afib", case_id="c1",
        text="What is the apixaban dose in atrial fibrillation?",
        oracle_passage_ids=["afib-1"],
    )
    case = Case(id="c1", specialty="Cardiology", vignette="65yo with AFib.", questions=[q])
    client = _FakeClient()

    for arm in ("no_retrieval", "relevant", "irrelevant", "oracle"):
        rec = run_question(arm, case, q, client, passages, retriever=retriever, k=2)
        assert rec.arm == arm
        assert rec.model == "fake:echo"
        if arm == "no_retrieval":
            assert rec.context.passages == []
        elif arm == "relevant":
            assert any(p.id == "afib-1" for p in rec.context.passages)
        elif arm == "irrelevant":
            assert all("afib" not in p.topic_tags for p in rec.context.passages)
            assert all(p.id != "afib-1" for p in rec.context.passages)
        elif arm == "oracle":
            assert [p.id for p in rec.context.passages] == ["afib-1"]


def test_loads_real_amega_subset_if_present(tmp_path):
    # Skip gracefully if the AMEGA subset has not been generated.
    from pathlib import Path

    p = Path("data/amega/cardiology.json")
    if not p.exists():
        import pytest
        pytest.skip("Run scripts/prepare_amega.py first.")
    cases = load_cases(p)
    assert len(cases) == 4
    assert sum(len(c.questions) for c in cases) == 28


def test_write_run_is_atomic(tmp_path, monkeypatch):
    """A crash mid-write must not leave a file that the resume check accepts.

    write_run() writes to a temp path and renames. If the rename never happens,
    no *.json exists — so the trial is retried on resume rather than silently
    skipped with truncated content."""
    import os as _os

    from clinical_kb_grounding.arms import write_run
    from clinical_kb_grounding.schemas import ModelResponse, RetrievedContext, RunRecord

    rec = RunRecord(
        case_id="amega-1", question_id="amega-1-q1", arm="no_retrieval",
        model="m", context=RetrievedContext(arm="no_retrieval", passages=[]),
        response=ModelResponse(model="m", answer="hello"),
    )

    # Normal path: exactly one .json, no leftover .tmp, and it parses.
    path = write_run(rec, tmp_path)
    assert path.exists()
    assert list(tmp_path.glob("*.json.tmp")) == []
    RunRecord.model_validate_json(path.read_text())

    # Simulate dying during the rename: the .json must NOT appear.
    rec2 = rec.model_copy(update={"question_id": "amega-1-q2"})
    def _boom(src, dst):
        raise OSError("crash during rename")
    monkeypatch.setattr(_os, "replace", _boom)
    try:
        write_run(rec2, tmp_path)
    except OSError:
        pass
    assert not (tmp_path / "amega-1__amega-1-q2__no_retrieval__m__none__k-1.json").exists(), \
        "a partial write must not satisfy the resume check"


def test_corrupt_record_is_not_treated_as_complete(tmp_path):
    """A truncated record must fail the resume check so it gets regenerated."""
    from clinical_kb_grounding.arms import is_complete_run, read_run, write_run
    from clinical_kb_grounding.schemas import ModelResponse, RetrievedContext, RunRecord

    rec = RunRecord(
        case_id="amega-1", question_id="amega-1-q1", arm="no_retrieval",
        model="m", context=RetrievedContext(arm="no_retrieval", passages=[]),
        response=ModelResponse(model="m", answer="hello"),
    )
    good = write_run(rec, tmp_path)
    assert is_complete_run(good)
    assert read_run(good) is not None

    # Truncate it the way an interrupted write_text() would.
    good.write_text(good.read_text()[: len(good.read_text()) // 2])
    assert good.exists(), "still passes a naive .exists() resume check"
    assert not is_complete_run(good), "but must NOT count as complete"
    assert read_run(good) is None

    # Absent and empty files are handled too.
    assert not is_complete_run(tmp_path / "nope.json")
    empty = tmp_path / "empty.json"
    empty.write_text("")
    assert not is_complete_run(empty)
