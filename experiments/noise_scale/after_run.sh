#!/usr/bin/env bash
# Runs after E006's evaluation queue is empty (called by the e006-eval session; safe to re-run):
# the checks every 5k and the benchmark are already done by the queue (lean schedule), so only the report is left.
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
echo "$(date '+%F %T') after_run: start"
cd $root && baselines/mdm/.venv/bin/python experiments/noise_scale/compare.py
date '+%F %T' > $root/mdm_assets/save/E006_noise_scale5/DONE
echo "$(date '+%F %T') after_run: done -> experiments/noise_scale/RESULTS.md"
