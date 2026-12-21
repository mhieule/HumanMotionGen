#!/usr/bin/env bash
# Runs after E006's evaluation queue is empty (called by the e006-eval session; safe to re-run):
# the checks every 5k and the benchmark are already done by the queue (lean schedule), so only the report is left.
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
echo "$(date '+%F %T') after_run: start"
name=${NAME:-E006}; run=${RUN:-save/E006_noise_scale5}; S=${S:-5}
if [ "$name" = E006 ]; then out=RESULTS.md; args=(); else
    out=RESULTS_$name.md; args=(--run "$(basename $run)" --name $name --s $S --slide_rule --out experiments/noise_scale/$out \
        --plot experiments/noise_scale/plots/compare_$name.png --spec docs/superpowers/specs/2026-12-20-e006c-noise-scale-2.5-design.md); fi
cd $root && baselines/mdm/.venv/bin/python experiments/noise_scale/compare.py "${args[@]}"
date '+%F %T' > $root/baselines/mdm/$run/DONE
echo "$(date '+%F %T') after_run: done -> experiments/noise_scale/$out"
