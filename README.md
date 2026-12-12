# Guideline context narrows clinical language-model answers

Code, protocol and result tables for the study

> Xu BC, Lee JH, Issa M, Anyim A, Kolar G, Ayanian S, Kumar V, Kingsley T, Ryu AJ.
> *Guideline context narrows clinical language-model answers in a controlled retrieval study with
> blinded clinician review.* Manuscript submitted, 2026.

Five language models answered 136 open-ended management questions from the
[AMEGA benchmark](https://github.com/DATEXIS/AMEGA-benchmark) with no context, with retrieved guideline
passages, with the mapped guideline, and with verbatim answer-bearing sentences set against a
length-matched irrelevant twin. This repository holds what is needed to inspect and re-derive the reported
numbers: the generation and grading code, the analysis scripts, the prospectively specified protocol, and
the aggregate result tables.

This is research code for an evaluation study. Nothing here is intended for clinical use.

## What is here

| Path | Contents |
|---|---|
| `src/clinical_kb_grounding/` | Package: prompts and arms, retrieval (BM25, dense, reranking), model clients, grading |
| `scripts/` | Drivers that prepare the benchmark, build the index, generate answers, grade them, run the source-coverage audit, extract gold spans and build the clinician-review packets |
| `analysis/` | One script per analysis; `analysis/figures/` draws Figures 1 to 4 |
| `paper/npjdm/build_supplement.py` | Generates every supplementary table from `outputs/` |
| `outputs/`, `outputs/v2/` | Aggregate result tables behind the paper (`v2` = final judge prompt) |
| `docs/prereg_v2.md` | Protocol for the oracle experiment (H1 to H9), fixed before generation |
| `docs/PROMPT_ARMS_PROTOCOL.md` | Protocol for the post hoc prompt arms and the full-text re-audit |
| `configs/full_amega.yaml` | Run configuration, including the pinned AMEGA commit |

## What is not here, and why

- **AMEGA cases, questions and rubrics.** The benchmark's authors ask that examples not be shared
  publicly, to keep them out of model training data. Clone it from its own repository (commit `7e8b541`).
- **Guideline text.** The guidelines belong to their publishers. `data/README.md` lists the 23 documents by society, topic and year.
- **Per-record model outputs, grades, retrieval contexts, gold spans and clinician-review files.** They
  quote benchmark and guideline text. They are available from the corresponding author on reasonable
  request, as stated in the paper.

The tables in `outputs/` are keyed by case, question and criterion identifiers and contain no benchmark or
guideline text. Reviewer free-text notes are omitted, and the four clinician reviewers appear as R1 to R4
(R1 and R2: source-coverage label validation; R3 and R4: paired answer comparison).

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
make test
```

The tests need no data and no API access. Dense retrieval, reranking and the model clients need the
optional extras (`pip install -e ".[full]"`) and vendor API keys in the environment
(`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`).

## Reproducing the tables and figures

With the per-record results in place under `results/` and `results_v2/` and the benchmark under
`data/amega/` (layout in `data/README.md`):

```bash
make reproduce
```

This runs every analysis, redraws the figures into `paper/npjdm/figures/` and writes the supplementary
tables to `paper/npjdm/supplement.md`. No model API is called. Bootstrap seeds are fixed, so a clean run
leaves the tracked files under `outputs/` unchanged.

| Paper item | Script | Table |
|---|---|---|
| Fig. 1, Supp. Tables 1, 2 | `analysis/ceiling_and_multiplicity.py` | `outputs/v2/multiplicity_primary.csv` |
| Supp. Tables 3a, 3b | `analysis/effect_by_entailment.py` | `outputs/v2/fig_effect_by_entailment.csv` |
| Fig. 2, Supp. Tables 4, 5 | `analysis/retrieval_hits.py`, `analysis/retriever_recall.py` | `outputs/v2/effect_by_hit.csv`, `outputs/retriever_recall_*.csv` |
| Fig. 3, Table 2, Supp. Tables 6 to 8, 19, 23 | `analysis/phase4_analysis.py`, `analysis/robustness_reviewer.py` | `outputs/phase4_hypotheses.csv`, `outputs/robust_*.csv` |
| Supp. Tables 10, 11, 18 | `analysis/mechanism_descriptives.py`, `analysis/loss_by_section.py` | `outputs/v2/mechanism_narrowing.csv`, `outputs/v2/loss_by_section.csv` |
| Fig. 4, Table 3, Supp. Tables 13 to 16 | `analysis/phase5_reviews.py` | `outputs/review_*.csv` |
| Supp. Table 20 | `analysis/second_judge_grid.py` | `outputs/second_judge_grid.csv` |
| Supp. Tables 21, 22 | `analysis/length_and_truncation.py` | `outputs/v2/answer_length_by_condition.csv` |
| Supp. Tables 24, 25 | `analysis/prompt_arms.py` | `outputs/prompt_arms_contrasts.csv` |
| Supp. Table 26 | `analysis/reaudit_full_guideline.py` | `outputs/v2/reaudit_by_case.csv` |
| Supp. Table 27 | `analysis/mapping_sensitivity.py` | `outputs/v2/mapping_sensitivity.csv` |

## Re-running the experiments

Generation and grading call the vendors' APIs and cost money. The order used in the study:

1. `scripts/prepare_amega.py` converts the AMEGA CSVs to `data/amega/cases.json`.
2. `scripts/build_corpus.py`, `scripts/build_index.py` and `scripts/precompute_query_embeddings.py` chunk
   the guideline text and build the BGE-M3 index.
3. `scripts/run_full_amega.py` (synchronous) and `scripts/run_batch.py` (batch endpoints) generate the
   primary grid; `scripts/run_batch.py --mode grade` grades it.
4. `scripts/check_rubric_staleness.py --all-criteria` runs the source-coverage audit;
   `scripts/extract_gold_passages.py` extracts gold spans; `scripts/rewrite_queries.py` writes the
   rewritten queries for the strong retriever; `analysis/build_oracle_contexts.py` builds the
   gold-evidence and distractor contexts.
5. `scripts/run_phase4_generate.py` generates the oracle, secondary and post hoc arms;
   `scripts/run_phase4_grade.sh`, `scripts/run_phase4_regrade.sh` and `scripts/run_second_judge_grid.sh`
   grade them with the primary and second judges.
6. `scripts/reaudit_full_guideline.py` runs the full-text re-audit.
7. `scripts/build_review_packets.py` and `scripts/build_comparison_packet.py` build the blinded
   clinician-review packets.

Several scripts can mirror their output to a Google Cloud Storage bucket. The bucket and project names
are placeholders (`your-gcs-bucket`, `your-gcp-project`); set your own or run locally.

Model identifiers are those served by the vendors between August and October 2026. Exact served
revisions were not recorded, so a rerun will not reproduce individual answers.

## Protocol provenance

`docs/prereg_v2.md` is the protocol of the oracle experiment, byte for byte as it was tagged `prereg-v2`
in the study's private working repository before any oracle-experiment generation
(commit `f2148ea0c20785c328f3c13e3e687ad49d9d327a`, 18 September 2026, 16:02 US Central;
SHA-256 of the file `41ebcc0a3cc421d01a88408e5cf5debe1415b8b9186fc822f09bfcbb5e07ed79`). It was written
after the results of the primary grid were known and was not deposited in a public registry. This
repository starts from a fresh history, so the tag itself is not here; the private history can be shown
to editors and reviewers. The protocol refers to internal storage locations that are not public.

## Licence

Code is released under the MIT licence (`LICENSE`). AMEGA and the clinical guidelines are covered by
their own terms and are not redistributed.

## Contact

Alexander J. Ryu, Mayo Clinic (corresponding author; address in the paper).
