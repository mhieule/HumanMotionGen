#!/usr/bin/env bash
# Runs after E005c's evaluation queue is empty (called by the e005c-eval session; safe to re-run):
# the checks every 5k and the benchmark are already done by the queue (lean schedule), so only the report is left.
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
echo "$(date '+%F %T') after_run: start"
cd $root && baselines/mdm/.venv/bin/python experiments/text_proj/compare.py
date '+%F %T' > $root/mdm_assets/save/E005c_qwen4b_learnedproj/DONE
echo "$(date '+%F %T') after_run: done -> experiments/text_proj/RESULTS.md"
