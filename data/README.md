# Data layout

Nothing in this directory is committed except small paraphrased fixtures used by the unit tests
(`guidelines/cardiology/seed_*.md`). To run the analyses, place the following locally.

## Benchmark

`data/amega/cases.json`, built from the AMEGA CSVs at commit `7e8b541` of
<https://github.com/DATEXIS/AMEGA-benchmark>:

    git clone https://github.com/DATEXIS/AMEGA-benchmark data/external/amega-benchmark
    PYTHONPATH=src python3 scripts/prepare_amega.py --amega-root data/external/amega-benchmark --out data/amega/cases.json

The study analyses cases 1 to 20 (136 questions, 1,337 criteria). Please respect the benchmark authors'
request not to share its examples publicly.

## Guideline corpus

`data/processed/indexes/bge-m3/{faiss.index, chunks.jsonl, query_cache.npz}`, built from the text of 23
guideline PDFs (one per case for cases 1 to 20, plus three for cases 21 to 24, which are not analysed).
The guidelines are the property of their publishers and must be obtained from them. The file name each
case maps to gives the society, topic and year, and is defined in `CASE_TO_PDF` in
`src/clinical_kb_grounding/retrieval/dense.py`; full titles are in Supplementary Table 17 of the paper.

| Cases | Guideline file key |
|---|---|
| 1 | `case01_esmo_early_breast_cancer_2024` |
| 2 | `case02_esmo_nsclc_2023` |
| 3 | `case03_eau_prostate_cancer_2024` |
| 4 | `case04_esmo_colon_cancer_2020` |
| 5 | `case05_eau_renal_cell_carcinoma_2024` |
| 6 | `case06_esc_hypertension_2024` |
| 7 | `case07_esc_chronic_coronary_syndromes_2024` |
| 8 | `case08_esc_acs_2023` |
| 9 | `case09_esc_heart_failure_2021` |
| 10 | `case10_wao_anaphylaxis_2020` |
| 11 | `case11_gina_asthma_2024` |
| 12 | `case12_gold_copd_2024` |
| 13 | `case13_easl_decompensated_cirrhosis_2018` |
| 14 | `case14_kdigo_aki_2012` |
| 15 | `case15_kdigo_ckd_2024` |
| 16 | `case16_ada_standards_of_care_2024` |
| 17 | `case17_wses_appendicitis_2020` |
| 18 | `case18_aha_stroke_2019` |
| 19 | `case19_dhhs_hiv_2024` |
| 20 | `case20_apa_depression_2019` |
| 21, 23 | `case21_23_aasld_hcc_2023` |
| 22 | `case22_aasld_ascites_sbp_hrs_2021` |
| 24 | `case24_aasld_cirrhosis_nutrition_2021` |

## Per-record results (on request)

The analysis scripts read these directories. They are not in the repository because they quote benchmark
and guideline text; they are available from the corresponding author on reasonable request.

| Directory | Contents |
|---|---|
| `results/runs*`, `results/grades*` | Primary-grid generations and first-pass grades, one JSON per question, condition and model, plus ordering, placement and repeat controls |
| `results/staleness_all/` | Source-coverage audit verdicts, one JSON per question |
| `results_v2/phase2/` | Gold spans, oracle and distractor contexts, rewritten queries |
| `results_v2/phase4/` | Oracle, secondary and post hoc arms; `grades_v2/` (final judge prompt, all answers) and `grades_v2_sonnet/` (second judge) |
| `results_v2/reaudit_full/` | Full-text re-audit verdicts |
| `results_v2/phase5/` | Clinician-review packets, blinding keys and returned files (`returns/review_R1.csv`, `review_R2.csv`, `comparison_R3.csv`, `comparison_R4.csv`) |
