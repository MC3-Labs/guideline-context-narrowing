# Phase 0.5 - reproduction of Fig 1a / Table 2 / Table 4 from the grade archive

Source: local mirrors of gs://your-gcs-bucket/llm_w_wo_kb/results/ (grades, grades_haiku, grades_lite, grades_pro), judge = gemini-3.5-flash, cases 1-20, 5440 question-level grades.
Bootstrap: 2000 case-clustered paired draws, numpy default_rng(seed=0). The original script is untracked (draft S3.3), so the seed is unknown.

- Fig 1a point estimates: 35/35 match the published values exactly at 3 dp.
- Fig 1a significance stars (CI entirely below 0): 35/35 agree with the published table.
- Table 4 arm means: 20/20 match exactly at 3 dp.
- Table 2 matched-k point estimates: 15/15 match exactly at 3 dp; largest CI-bound deviation 0.003 (seed-dependent).

Non-matching cells (if any):
  none
