"""Case-id normalization, case->PDF mapping, and case-subset selection."""
from __future__ import annotations

import pytest

from clinical_kb_grounding.data import filter_cases, parse_case_spec
from clinical_kb_grounding.retrieval.dense import CASE_TO_PDF, case_to_pdf, normalize_case_id
from clinical_kb_grounding.schemas import Case, Question
from scripts.prepare_amega import _parse_csv_text


def _case(cid: str) -> Case:
    return Case(id=cid, specialty="Cardiology", vignette="v",
                questions=[Question(id=f"{cid}-q1", case_id=cid, text="q")])


@pytest.mark.parametrize("raw,expected", [
    ("amega-6", "6"),      # what prepare_amega.py actually emits
    ("amega-24", "24"),
    ("case_06", "6"),
    ("case-06", "6"),
    ("06", "6"),
    ("6", "6"),
    (6, "6"),
])
def test_normalize_case_id_handles_all_id_spellings(raw, expected):
    assert normalize_case_id(raw) == expected


def test_case_to_pdf_resolves_the_prepare_amega_id_format():
    # Regression: the previous implementation returned "caseamega-6.pdf" for
    # this input, which matches no chunk. That silently emptied the oracle arm
    # and un-filtered the irrelevant arm, collapsing the 4-arm design to 2.
    assert case_to_pdf("amega-6") == "case06_esc_hypertension_2024.pdf"
    assert case_to_pdf("amega-1") == "case01_esmo_early_breast_cancer_2024.pdf"
    assert case_to_pdf("amega-24") == "case24_aasld_cirrhosis_nutrition_2021.pdf"


def test_case_to_pdf_never_fabricates_a_filename():
    with pytest.raises(KeyError):
        case_to_pdf("amega-99")
    with pytest.raises(ValueError):
        case_to_pdf("no-digits-here")


def test_every_mapped_pdf_is_reachable_for_every_known_case():
    for cid in CASE_TO_PDF:
        assert case_to_pdf(f"amega-{cid}") == CASE_TO_PDF[cid]


@pytest.mark.parametrize("spec,expected", [
    ("1-20", set(range(1, 21))),
    ("1,2,3", {1, 2, 3}),
    ("1-5,10,15-17", {1, 2, 3, 4, 5, 10, 15, 16, 17}),
    ("7", {7}),
    (" 1 , 2 ", {1, 2}),
])
def test_parse_case_spec(spec, expected):
    assert parse_case_spec(spec) == expected


def test_parse_case_spec_rejects_bad_input():
    with pytest.raises(ValueError):
        parse_case_spec("20-1")   # inverted range
    with pytest.raises(ValueError):
        parse_case_spec("")


def test_filter_cases_selects_published_scope():
    cases = [_case(f"amega-{i}") for i in range(1, 25)]
    subset = filter_cases(cases, "1-20")
    assert len(subset) == 20
    assert [c.id for c in subset][-1] == "amega-20"
    # the four Jan-2026 hepatology additions are excluded
    assert not any(c.id in {"amega-21", "amega-22", "amega-23", "amega-24"} for c in subset)


def test_filter_cases_raises_when_nothing_matches():
    cases = [_case(f"amega-{i}") for i in range(1, 5)]
    with pytest.raises(ValueError):
        filter_cases(cases, "90-95")


def test_amega_csv_parser_normalizes_embedded_newlines():
    crlf = 'id,text\r\n1,"line one\r\nline two"\r\n'
    lf = 'id,text\n1,"line one\nline two"\n'
    assert _parse_csv_text(crlf) == _parse_csv_text(lf)
    assert _parse_csv_text(crlf)[0]["text"] == "line one\nline two"
