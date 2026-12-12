# Prompt-sensitivity arms and full-text re-audit — protocol

*Written 25 November 2026, before any generation or audit call for these experiments. Post hoc:
prompted by coauthor feedback on the circulated draft, after all results of the primary grid and
the pre-registered oracle experiment (`prereg-v2`) were known. Experiment id `prompt-arms-v1`.*

## Why

Every condition in the study told the model to cite the passages it relied on, and every user
prompt ended by asking for "(3) any passage ids you relied on". Gold-evidence answers cite in
100% of cases, so the narrowing seen in H3 cannot be separated from the citation instruction with
existing data. Separately, the ignore-if-irrelevant note recovered about half the retrieval
penalty, which suggests the result is sensitive to how the passages are framed.

## Arms

Same five models, settings, batch endpoints and judge prompts as `prereg-v2`. One generation per
question per arm.

| Arm | Questions | Context | Change from the comparison arm |
|---|---|---|---|
| `gold_no_citation` | 94 | gold-evidence context, evidence-first layout | citation sentence removed from the system prompt; item (3) removed from the user prompt |
| `no_context_no_citation` | 94 | none, evidence-first layout | same no-citation prompts; matched baseline for the arm above |
| `gold_supplement` | 94 | gold-evidence context, evidence-first layout | supplement note appended to the passage block; citation instruction kept |
| `retrieved_supplement` | 136 | archived dense-retrieval passages, k = 5, original layout | supplement note appended to the passage block; citation instruction kept |

**No-citation system prompt.** The study system prompt with the sentence "When you rely on a
passage, cite it by its bracketed id, e.g. [P3]." deleted. Nothing else changes; passages keep
their `[P1]` headers.

**No-citation user prompt.** Ends "Respond with: (1) the recommended management, (2) the key
reasoning."

**Supplement note.** "Note: these passages may cover only part of what the question asks. Use
them to support or correct specific points, but do not limit your answer to what they cover:
answer as completely as you would without them, drawing on your own knowledge of current
guideline-based management."

## Contrasts

Estimator as in `prereg-v2`: paired differences, case-clustered bootstrap (10,000 draws), Holm
within each family of five models. Primary judge Gemini 3.5 Flash; Claude Sonnet 5 regrades every
new answer and signs are compared.

| | Contrast | Population | Reading |
|---|---|---|---|
| P1 | `gold_no_citation` − `no_context_no_citation` | unsupported criteria in the 94 questions (n = 549) | H3 without the citation instruction. If the instruction causes the narrowing, the loss shrinks towards zero; compare with the registered H3 (−0.04 to −0.26). |
| P2 | `gold_supplement` − `no_context_v2` | same | H3 with the supplement note. |
| P3 | P1 and P2 arms against their baselines | criteria supported by the gold spans (n = 453) | Does the lift on supported criteria (H1) survive? |
| P4 | each gold arm − its no-context baseline; `gold_no_citation` − `gold_padded`; `gold_supplement` − `gold_padded` | question level, 94 | Net effect. |
| P5 | `retrieved_supplement` − retrieved k = 5; − no context; − `ignore_if_irrelevant` | question level, 136 | Does the note help under real retrieval, and more than the ignore note? |
| P6 | `no_context_no_citation` − `no_context_v2` | question level, 94 | Prompt check: removing the citation request should not move unaided answers. |

Answer length is reported for every arm. No decision rule: these are sensitivity analyses and
are reported whatever they show.

## Full-text re-audit

The source-coverage audit read the text supplied in the full-guideline condition. For 15 of 20
guidelines that was the 200 passages most similar to the question, on average half of the
document. 651 of the 853 "absent" labels are in those 15 cases.

For every question in those cases with at least one criterion labelled absent, the same model
(Gemini 3.5 Flash), system prompt and output format are run over the passages of the guideline
that were **not** in the original context, in document order, in blocks of at most 200 passages
(the size the original audit read). Only the criteria labelled absent are listed. A verdict of
supported or contradicted is kept only if its quote is found verbatim in the block, as before. A
criterion moves from absent to supported if any block supports it, and to contradicted only if a
block contradicts it and none supports it.

Reported: the number of absent labels that change, by case; the revised automated shares; and the
question-level and criterion-level results that depend on the labels, recomputed with the revised
labels as a sensitivity analysis. The clinician validation is not repeated; changed labels are
listed so that a sample can be reviewed.
