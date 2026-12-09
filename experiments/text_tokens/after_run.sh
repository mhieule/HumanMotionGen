#!/usr/bin/env bash
# Runs after E005b's evaluation queue is empty (called by the e005b-eval session; safe to re-run, skips done work):
#   1. the 18 visualization prompts x seeds 0-9 at E005b's 25k..200k checkpoints (paired with E003's and E005's vis_all)
#   2. the order prompts (experiments/text_tokens/order_prompts.json, if present) x seeds 0-9 at 175k + 200k,
#      for E003, E005 and E005b (same noise in all three)
#   3. compare.py -> experiments/text_tokens/RESULTS.md and plots/compare.png; writes DONE
# Run from baselines/mdm.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
py=$root/baselines/mdm/.venv/bin/python
c=save/E005b_qwen4b_tokens
seeds="0 1 2 3 4 5 6 7 8 9"
echo "$(date '+%F %T') after_run: start"

if [ ! -f $c/vis_all/scores.json ]; then
    echo "$(date '+%F %T') E005b prompt samples (25k..200k, seeds 0-9)"
    $py $root/experiments/visualize/sample_checkpoints.py --run $c \
        --steps 25000 50000 75000 100000 125000 150000 175000 200000 --seeds $seeds \
        --weights ema --scale 2.5 --out $c/vis_all > $c/eval/vis_all.log 2>&1 || echo "FAILED: vis_all, see $c/eval/vis_all.log"
fi

if [ -f $here/order_prompts.json ]; then
    for r in save/E003_mdm50_baseline save/E005_qwen4b_text $c; do
        [ -f $r/vis_order/scores.json ] && continue
        echo "$(date '+%F %T') order prompts for $r (175k, 200k, seeds 0-9)"
        $py $root/experiments/visualize/sample_checkpoints.py --run $r --steps 175000 200000 --seeds $seeds \
            --weights ema --scale 2.5 --prompts $here/order_prompts.json --out $r/vis_order \
            > $c/eval/vis_order_$(basename $r).log 2>&1 || echo "FAILED: vis_order $r, see $c/eval/vis_order_$(basename $r).log"
    done
fi

cd $root
$py experiments/text_tokens/compare.py
date '+%F %T' > $root/mdm_assets/save/E005b_qwen4b_tokens/DONE
echo "$(date '+%F %T') after_run: done -> experiments/text_tokens/RESULTS.md"
