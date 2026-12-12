#!/bin/zsh
# Phase 4 regrade: every archived run record graded with the pre-registered
# judge prompt (gemini-3.5-flash, case_question_rubric_penalty_v2), batch API.
# Originals untouched; outputs under results_v2/phase4/grades_v2/<dir>/.
set -u
cd "$(dirname "$0")/.."
for d in runs runs_haiku runs_pro runs_lite runs_oracle_shuffled runs_lite_stitched runs_replicate runs_pro_default runs_place; do
  echo "=== $d $(date -u +%H:%M:%S) ==="
  python3 scripts/run_batch.py --mode grade --model gemini-3.5-flash --include-case --penalty-aware \
    --runs-dir results/$d --out results_v2/phase4/grades_v2/$d --state .batch_grade_v2_$d.json \
    --poll-seconds 60 --max-passes 3 || echo "FAILED $d"
done
echo "=== regrade done $(date -u +%H:%M:%S) ==="
