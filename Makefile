# Regenerate every table and figure of the study from the per-record results.
#
#   make venv        create .venv and install the package with dev extras
#   make test        unit tests (no data or API access needed)
#   make reproduce   all analyses -> figures -> supplementary tables
#
# `reproduce` needs the per-record results under results/ and results_v2/ and the benchmark under
# data/amega/ (see data/README.md). It never calls a model API. Bootstrap seeds are fixed, so a
# clean run leaves `git status outputs paper` unchanged.

PY ?= python3
VENV ?= .venv
V2 := CKBG_JUDGE=v2 $(PY)

.PHONY: help venv test reproduce figures supplement

help:
	@sed -n '1,10p' Makefile

venv:
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install -U pip
	$(VENV)/bin/pip install -e ".[dev]"

test:
	PYTHONPATH=src:. $(PY) -m pytest tests -q

reproduce:
	@echo "== regression check against the first grading =="
	$(PY) analysis/reproduce_fig1a.py > /dev/null
	@echo "== primary grid and stratified analyses (final judge prompt) =="
	$(V2) analysis/ceiling_and_multiplicity.py > /dev/null
	$(V2) analysis/effect_by_entailment.py > /dev/null
	$(V2) analysis/retrieval_hits.py > /dev/null
	$(V2) analysis/mechanism_descriptives.py > /dev/null
	$(V2) analysis/effect_by_difficulty.py > /dev/null
	$(V2) analysis/length_and_truncation.py > /dev/null
	$(V2) analysis/loss_by_section.py > /dev/null
	$(PY) analysis/second_judge_grid.py > /dev/null
	@echo "== sensitivity to the first grading prompt =="
	$(PY) analysis/penalty_correction.py > /dev/null
	@echo "== retrieval pipelines (rankings cached in outputs/retriever_rankings.json) =="
	KMP_DUPLICATE_LIB_OK=TRUE $(PY) analysis/retriever_recall.py --use-cache > /dev/null
	KMP_DUPLICATE_LIB_OK=TRUE $(PY) analysis/retriever_recall.py --use-cache --gold results_v2/phase2/gold_passages/gold_passages.jsonl --tag sonnet_gold > /dev/null
	@echo "== prospectively specified oracle experiment and secondary arms; robustness =="
	$(PY) analysis/phase4_analysis.py > /dev/null
	$(PY) analysis/robustness_reviewer.py > /dev/null
	@echo "== post hoc: full-text re-audit, prompt-sensitivity arms, mapping sensitivity =="
	$(PY) analysis/reaudit_full_guideline.py > /dev/null
	$(PY) analysis/prompt_arms.py > /dev/null
	$(V2) analysis/mapping_sensitivity.py > /dev/null
	@echo "== clinician review =="
	@if [ -f results_v2/phase5/returns/review_R1.csv ]; then $(PY) analysis/phase5_reviews.py > /dev/null; else echo "   skipped: reviewer files not present"; fi
	$(MAKE) figures supplement

figures:
	cd analysis/figures && for f in fig1_grid fig2_retrieval fig3_oracle fig4_clinicians; do $(PY) $$f.py > /dev/null; done

supplement:
	$(PY) paper/npjdm/build_supplement.py
