#!/bin/zsh
# Grade Phase 4 generations with the pre-registered judge prompt
# (gemini-3.5-flash, case_question_rubric_penalty_v2). Usage:
#   scripts/run_phase4_grade.sh            # all arms
#   scripts/run_phase4_grade.sh gold_padded distractor_only
# Second judge (H9): scripts/run_phase4_grade.sh --judge claude-sonnet-5 gold_padded distractor_only no_context_v2
set -u
cd "$(dirname "$0")/.."
JUDGE=gemini-3.5-flash
if [[ "${1:-}" == "--judge" ]]; then JUDGE=$2; shift 2; fi
ARMS=("$@"); [[ ${#ARMS[@]} -eq 0 ]] && ARMS=(gold_padded distractor_only no_context_v2 strong_retriever ignore_if_irrelevant sandwiched_full_source repeat)
for arm in $ARMS; do
  for rd in results_v2/phase4/$arm/runs_*; do
    [[ -d $rd ]] || continue
    m=${rd##*/runs_}
    echo "=== $arm $m judge=$JUDGE $(date -u +%H:%M:%S) ==="
    python3 scripts/run_batch.py --mode grade --model $JUDGE --include-case --penalty-aware \
      --runs-dir $rd --out results_v2/phase4/$arm/grades_${m}__by_$JUDGE --state .batch_p4grade_${arm}_${m}_$JUDGE.json \
      --poll-seconds 60 --max-passes 3 || echo "FAILED $arm $m"
  done
done
echo "=== grading done $(date -u +%H:%M:%S) ==="
