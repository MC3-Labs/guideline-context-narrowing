# Pre-registration v2 — Phase 4 generation arms of the AMEGA context experiment

**Status: APPROVED by A. Ryu on 2026-09-18; tagged `prereg-v2`.** OSF posting
declined; the git tag is the timestamp of record and the paper says so. Any
change after the tag creates a new version and is reported as a deviation.

Repo `MC3-Labs/clinical-kb-grounding`; data `gs://mc3-lab/llm_w_wo_kb/`; new
outputs under `results_v2/phase4/<arm>/` with a manifest per batch (model,
prompt sha256, config, seed, timestamp, batch ids, cost). Existing results are
never modified.

## 1. Background and what is already known (Phases 0–2)

- Five models × 8 context conditions × 136 questions (cases 1–20): every
  context condition lowered question-level rubric attainment; 31/35 contrasts
  survive Holm after the penalty-denominator correction.
- Criterion level: the penalty is confined to criteria whose supporting text
  was **not** in the supplied context. Where the retriever delivered the
  supporting chunk (9–17 % of SUPPORTED criteria), the effect was ≥ 0.
- Losses concentrate in criteria the context did not cover ("narrowing"), in
  all 20 model × condition cells tested.
- Full mapped source: null on SUPPORTED criteria, negative on ABSENT.
- Gold spans exist for 453 SUPPORTED criteria (94 questions); an oracle context
  (gold + matched filler, 11.2K chars, 7 % gold) and a slot-matched
  distractor-only twin are built. The strongest retriever we could build
  (3 rewritten queries → hybrid → reranker) reaches criterion recall@5 = 0.20.

## 2. Hypotheses (fixed before any Phase 4 generation)

Effects are differences in mean attainment, paired within (question,
criterion) or within question, positive = context helps.

| id | contrast | population | prediction |
|---|---|---|---|
| H1 | gold_padded − no_context | SUPPORTED criteria with a gold span (453), each model | **> 0** for all five models |
| H2 | gold_padded − distractor_only | same | **> 0** for all five models (the identified grounding effect: same length, layout, slots) |
| H3 | gold_padded − no_context | ABSENT criteria in the same 94 questions | **< 0** for the four smaller models (narrowing negative control); Opus ≈ 0 |
| H4 | gold_padded − distractor_only | ABSENT criteria | **≈ 0** (both contexts uncover these criteria equally) |
| H5 | strong_retriever k=5 − BGE-M3 k=5 | SUPPORTED criteria, two cheap-arm models | **> 0**, magnitude ≈ Δrecall × (hit − miss gap) ≈ 0.08 × 0.17 ≈ +0.014 |
| H6 | strong_retriever k=5 − no_context | question level, two models | **< 0** (recall 0.20 is too low for grounding to dominate narrowing) |
| H7 | ignore_if_irrelevant k=5 − BGE-M3 k=5 | question level, two models | **≥ 0** but the arm remains **< no_context** |
| H8 | position ablation, per `docs/POSITION_ABLATION_PROTOCOL.md` | question level, two models | sandwiched full source recovers part of the gap; report `recovered_fraction` |
| H9 | second-judge replication | all primary contrasts | every sign in the primary contrasts replicates under Sonnet 5 |

H1–H4 are the primary family (the oracle arm is decisive). H5–H7 are
secondary. H8–H9 are robustness.

## 3. Design

### 3.1 Models, settings (unchanged from the archive)

`claude-opus-5` (effort medium), `claude-haiku-4-5` (temperature 0),
`gemini-3.5-flash` (default thinking), `gemini-3.1-pro-preview`
(thinking_budget 2048), `gemini-3.5-flash-lite` (thinking_budget 1024). All
via the batch APIs (`scripts/run_batch.py` machinery). Served revisions are
recorded from the API response where available.

### 3.2 Arms

| arm | models | questions | context | prompt layout |
|---|---|---|---|---|
| `gold_padded` | all 5 | 94 with gold | `results_v2/phase2/oracle_contexts/contexts.jsonl` (sha in its manifest) | evidence-first (§3.3) |
| `distractor_only` | all 5 | same 94 | same file, `arm = distractor_only` | evidence-first |
| `no_context_v2` | all 5 | same 94 | none | evidence-first (`# Reference passages\n(no reference passages provided)` retained so the only difference is the passages) |
| `strong_retriever` k=5 | flash, haiku | 136 | top-5 of `rw3+hybrid+rerank100` (rankings in `outputs/.retriever_rankings.json`) | evidence-first |
| `ignore_if_irrelevant` k=5 | flash, haiku | 136 | the archived BGE-M3 k=5 passages | archive layout + one added sentence (§3.3) |
| `sandwiched_full_source` | flash, haiku | 136 | archived oracle (200-chunk) passages | sandwich (§3.3), per upstream protocol |
| `repeat` ×3 | flash | 94 (oracle) / 136 (others) | `no_context_v2`, BGE-M3 k=5 (archive layout), `gold_padded` | as the arm being repeated |

`no_context_v2` is generated fresh rather than reusing the archive because the
layout differs (passages block before the case). H1/H3 use `no_context_v2`;
the archive no-context arm is a secondary comparator.

### 3.3 Prompts (verbatim)

System prompt, all arms (unchanged from the archive, `arms.SYSTEM_PROMPT`):

```
You are a careful clinical decision-support assistant. Answer the question about the case using the most current guideline-based management. If reference passages are provided, you may use them, but only if they are clinically relevant; ignore irrelevant passages. When you rely on a passage, cite it by its bracketed id, e.g. [P3]. Be specific about thresholds, doses, and next steps.
```

Evidence-first user prompt (`arms._build_evidence_user_prompt`, upstream frozen
layout `evidence_first_case_question_last_v1`):

```
# Reference passages
[P1] (<source>)
<text>

[P2] ...

# Case
<vignette>

# Question
<question>

Respond with: (1) the recommended management, (2) the key reasoning, (3) any passage ids you relied on.
```

Archive layout (`arms._build_user_prompt`): `# Case` → `# Reference passages` →
`# Question` → same closing line. Sandwich layout
(`arms._build_user_prompt_sandwiched`): `# Case` → `# Question` →
`# Reference passages` → `# Question (repeated)` → closing line.

`ignore_if_irrelevant`: archive layout with this sentence inserted as the last
line of the `# Reference passages` block:

```
Note: these passages were retrieved automatically and may be irrelevant to this case. If a passage is not relevant, disregard it entirely and answer from your own knowledge.
```

### 3.4 Grading

Judge model fixed: `gemini-3.5-flash`, default thinking, batch. **Judge prompt
variant `case_question_rubric_penalty_v2`** (upstream `eval._grader_user_prompt`
with `include_case=True, penalty_aware=True`): the judge sees the case vignette,
question, candidate answer and rubric; negative-weight items are scored 1.0
only when the candidate commits the penalised action; total = Σ w·s / Σ
positive w (`amega_penalty_v1`). Grader system prompt unchanged
(`eval.GRADER_SYSTEM`).

The **entire primary grid (5,440) and the controls it is compared with (816)
are regraded with this same variant** so that every contrast in the paper uses
one judge prompt. Legacy grades remain as a sensitivity analysis. Grade files
carry `grader_prompt_variant` and `scoring_variant` and live in
`results_v2/phase4/grades_v2/`.

Second judge (H9): `claude-sonnet-5`, same prompt text, adapted only for API
format, on `no_context_v2`, BGE-M3 k=5 (regraded), `gold_padded`,
`distractor_only` for all five models. Agreement = criterion-level Cohen's κ
and sign replication of the primary contrasts.

### 3.5 Outcomes

Primary: criterion-level attainment (judge score ∈ {0, .5, 1}), paired on
(question, criterion), stratified by the entailment label
(`results/staleness_all`). Secondary: question-level weighted score
(`amega_penalty_v1`). Judge-omitted criteria are dropped from the pair, and
the count is reported; any record with < 100 % rubric coverage is regraded
once before analysis.

### 3.6 Inference

Case-clustered paired bootstrap, 20 cases, 10,000 draws, percentile 95 %
intervals, two-sided bootstrap p. Holm within each hypothesis family across
models (5 tests for H1–H4 each; 2 for H5–H7). The estimator is
`analysis/common.py::cluster_boot`, fixed in Phase 1.

Repeated sampling (H-none, descriptive): within-cell SD of the three extra
generations per (question, arm), and the share of the between-arm effect
variance it accounts for.

### 3.7 Exclusions, fixed in advance

- 42 questions have no gold span and are excluded from the oracle arms (listed
  in `outputs/oracle_context_summary.csv` by absence).
- The 10 criteria without an accepted gold span are excluded from the
  SUPPORTED stratum of H1/H2 and reported separately.
- Generations that fail (empty answer, API error after 3 passes) are reported
  and excluded pairwise; no imputation.

## 4. Decision rule for the paper's framing

| outcome pattern | conclusion |
|---|---|
| H1 and H2 hold, H3 holds | Context both grounds and narrows: evidence lifts what it supports and depresses the rest. Paper reframes around narrowing + low passage recall; retrieval quality is the lever. |
| H1 holds, H2 fails (gold ≈ distractor) | The "lift" is a generic effect of the evidence-first layout, not the evidence. Report as null grounding effect. |
| H1 fails (gold does not lift SUPPORTED criteria) | Models do not use answer-bearing evidence even when present. This is the strongest version of the current paper's claim; report as such. |
| H3 fails (no ABSENT penalty in the oracle arm) | Narrowing was a property of long/irrelevant context, not of context per se; the archive penalty is attributable to retrieval failure. |
| H6 fails (strong retriever ≥ no context) | Report as the positive headline; the archive result was a retrieval-quality artefact. |

## 5. Cost (batch rates, from recorded token counts; `outputs/phase4_cost_estimate.json`)

| item | est. |
|---|---:|
| 4.1 oracle arms, 940 generations | $15 |
| 4.2 strong retriever, 272 | $2 |
| 4.3 ignore-if-irrelevant, 272 | $2 |
| 4.4 repeated sampling, 1,380 (Flash) | $15 |
| position ablation, 272 | $19 |
| grading all new generations, Gemini v2 (3,136) | $22 |
| regrade primary grid, Gemini v2 (5,440) | $39 |
| regrade controls (816) | $6 |
| 4.5 second judge, Sonnet 5 (2,300) | $16 |
| **total** | **≈ $135** |

Run order: regrade (needed for every comparator) → 4.1 → 4.2 → 4.3 → position
ablation → 4.4 → 4.5. Stop and ask at 75 % of the $400 cap.

## 6. Registration text (for OSF, if posted)

*Title:* Does answer-bearing evidence improve guideline-adherence scores of
clinical LLMs? A pre-registered oracle-context experiment on AMEGA.
*Hypotheses:* §2 verbatim. *Design:* §3. *Analysis:* §3.5–3.6.
*Data already inspected:* all archived arms (Phases 0–2); no Phase 4
generation has been run. *Timestamp:* git tag `prereg-v2` on
`MC3-Labs/clinical-kb-grounding`.
