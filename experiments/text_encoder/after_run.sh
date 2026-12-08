#!/usr/bin/env bash
# Runs after E005's evaluation queue is empty (called by the e005-eval session; safe to re-run, skips done work):
#   1. E003's test-split evaluation at 200k (it only has 600k/750k), so both runs have one at 200k
#   2. the 18 visualization prompts x seeds 0-9 at E005's 25k..200k checkpoints (paired with E003's vis_all)
#   3. compare.py -> experiments/text_encoder/RESULTS.md and plots/compare.png
# Run from baselines/mdm.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
py=$root/baselines/mdm/.venv/bin/python
a=save/E003_mdm50_baseline
b=save/E005_qwen4b_text
echo "$(date '+%F %T') after_run: start"

for w in ema raw; do
    name=s000200000_${w}_cfg2.5
    if [ -f $a/eval/test/$name.json ] && grep -q '"complete": true' $a/eval/test/$name.json; then continue; fi
    echo "$(date '+%F %T') E003 test evaluation at 200k ($w)"
    $py $root/experiments/tier0/eval_tier0.py --model_path $a/model000200000.pt --out_dir $a/eval/test \
        --name $name --split test --reps 20 --weights $w --scale 2.5 > $a/eval/test/$name.log 2>&1 \
        || echo "FAILED: E003 test $w, see $a/eval/test/$name.log"
done

if [ ! -f $b/vis_all/scores.json ]; then
    echo "$(date '+%F %T') E005 prompt samples (25k..200k, seeds 0-9)"
    $py $root/experiments/visualize/sample_checkpoints.py --run $b \
        --steps 25000 50000 75000 100000 125000 150000 175000 200000 --seeds 0 1 2 3 4 5 6 7 8 9 \
        --weights ema --scale 2.5 --out $b/vis_all > $b/eval/vis_all.log 2>&1 || echo "FAILED: vis_all, see $b/eval/vis_all.log"
fi

cd $root
$py experiments/text_encoder/compare.py
date '+%F %T' > $root/mdm_assets/save/E005_qwen4b_text/DONE
echo "$(date '+%F %T') after_run: done -> experiments/text_encoder/RESULTS.md"
