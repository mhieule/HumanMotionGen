#!/usr/bin/env bash
# GPU throughput test: is it worth running two trainings in parallel on the lab PC?
# Waits until E003 (training + its evaluation queue) has finished and the GPU is idle, then runs
#   P1 single     one training alone                       (baseline speed)
#   P2 pair       two trainings in parallel, default time-slicing
#   P3 pair_mps   two trainings in parallel under CUDA MPS
#   P4 single_mps one training alone under MPS               (MPS overhead)
#   P5 single_end one training alone again                   (drift / thermals)
# Each training = E003's recipe (released MDM-50 config) via the instrumented launcher, no checkpoints.
# Speed comes from train_log.jsonl (steps/s every 100 steps); GPU/RAM sampled every 5 s.
# Results: experiments/throughput/RESULTS.md (analyze.py); raw: mdm_assets/save/_throughput/
#     tmux new -d -s throughput experiments/throughput/run_throughput.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
mdm=$repo/baselines/mdm
out=save/_throughput
STEPS=${STEPS:-8000}
SKIP_WAIT=${SKIP_WAIT:-0}
cd "$mdm"
mkdir -p $out
log() { echo "$(date '+%F %T') $*" | tee -a $out/test.log; }

# ---- wait for E003 to finish and the GPU to go idle
if [ "$SKIP_WAIT" != 1 ]; then
    log "waiting for E003 training + evaluation queue to finish"
    while pgrep -f "train_instrumented.py --save_dir save/E003" >/dev/null \
          || ! grep -q "all jobs done" save/E003_mdm50_baseline/eval/watch.log; do sleep 120; done
    idle=0
    while [ $idle -lt 5 ]; do   # 5 consecutive idle minutes
        if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then idle=$((idle+1)); else idle=0; fi
        sleep 60
    done
fi
log "GPU idle, starting test ($STEPS steps per training)"

# ---- GPU / RAM sampler for the whole test
( echo "time,phase,util_pct,mem_mib,power_w,temp_c,sm_mhz,ram_used_gb,swap_used_gb"
  while true; do
      g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm --format=csv,noheader,nounits | tr -d ' ')
      r=$(free -g | awk '/Mem:/{m=$3} /Swap:/{s=$3} END{print m","s}')
      echo "$(date '+%F %T'),$(cat $out/PHASE 2>/dev/null),$g,$r"; sleep 5
  done ) > $out/gpu.csv &
sampler=$!
trap 'kill $sampler 2>/dev/null; echo quit | nvidia-cuda-mps-control 2>/dev/null' EXIT

train() {  # name seed
    rm -rf $out/$1
    .venv/bin/python "$repo/experiments/baseline/train_instrumented.py" --save_dir $out/$1 --overwrite \
        --dataset humanml --diffusion_steps 50 --seed $2 --num_steps $STEPS --save_interval 100000000 \
        --log_interval 100 --use_ema --train_platform_type NoPlatform > $out/$1.log 2>&1
}
phase() {  # phase_name run1 [run2]
    echo "$1" > $out/PHASE; log "phase $1 start"
    train "$1_a" 10 & p1=$!
    if [ $# -ge 3 ]; then train "$1_b" 11 & p2=$!; wait $p2 || log "phase $1 run b exited with an error"; fi
    wait $p1 || log "phase $1 run a exited with an error"
    log "phase $1 done"; echo idle > $out/PHASE; sleep 60
}
mps_on() {
    export CUDA_MPS_PIPE_DIRECTORY=$repo/mdm_assets/save/_throughput/mps_pipe CUDA_MPS_LOG_DIRECTORY=$repo/mdm_assets/save/_throughput/mps_log
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d; then sleep 3; log "MPS daemon started"; return 0; fi
    log "MPS daemon failed to start, skipping MPS phases"; return 1
}
mps_off() { echo quit | nvidia-cuda-mps-control; sleep 5; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; log "MPS daemon stopped"; }

phase single x
phase pair x x
if mps_on; then
    phase pair_mps x x
    phase single_mps x
    mps_off
fi
phase single_end x

kill $sampler
"$mdm/.venv/bin/python" "$here/analyze.py" --out "$mdm/$out" | tee -a $out/test.log
log "DONE"
touch $out/DONE
