#!/bin/zsh
# Second judge (claude-sonnet-5, same case-aware penalty-aware prompt) over the whole primary grid.
# Resumable: rerun to pick up where it stopped. Outputs: results_v2/phase4/grades_v2_sonnet/<dir>/
cd "$(dirname "$0")/.."
for d in runs runs_haiku runs_pro runs_lite; do
  echo "=== $d $(date -u +%H:%M:%S) ==="
  python3 scripts/run_batch.py --mode grade --model claude-sonnet-5 --include-case --penalty-aware \
    --runs-dir results/$d --out results_v2/phase4/grades_v2_sonnet/$d --state .batch_grade_v2s_$d.json --poll-seconds 60 --max-passes 3 || echo "FAILED $d"
done
echo "=== second-judge grid done $(date -u +%H:%M:%S) ==="
