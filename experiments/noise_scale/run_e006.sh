#!/usr/bin/env bash
# E006: E005d with noise scale s=5 (--noise_scale 5: the diffusion runs on the normalised motion divided by 5,
# i.e. every SNR / 25; MotionSpaceFlow source scale),
# 200k steps, lean evaluation schedule. Everything else is E005d (same model, seed, data order).
# Starts (or resumes) training, the checkpoint evaluator and TensorBoard in tmux sessions. Safe to re-run:
# a live session is left alone, training resumes from the newest checkpoint, finished evaluations are skipped.
#     experiments/noise_scale/run_e006.sh                   # start / resume all three sessions
#     experiments/noise_scale/status.sh                     # where is it? (any time)
#     tmux attach -t e006-train | e006-eval | e006-tb   # watch (detach: Ctrl-b d)
# TensorBoard with E005d overlaid: http://localhost:6011 (from elsewhere: ssh -L 6011:localhost:6011 <host>)
# Design: docs/superpowers/specs/2026-12-16-e006-noise-scale-design.md
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mdm=$root/baselines/mdm
base=$root/experiments/baseline
run=save/E006_noise_scale5
steps=200000
store=$root/mdm_assets/text_store/qwen3-emb-4b/pca512
tokens=$root/mdm_assets/text_store/qwen3-emb-4b/tokens/pca512

# E005d's training arguments unchanged, plus --noise_scale 5.
train_args="--save_dir $run --overwrite --dataset humanml --diffusion_steps 50 --seed 10 \
--num_steps $steps --save_interval 5000 --log_interval 100 --use_ema \
--train_platform_type TensorboardPlatform --text_store $store --text_tokens $tokens --text_xattn --noise_scale 5"

# Refuse to start unless every E006 check passed (test_noise_scale.py, check_speed.sh).
$mdm/.venv/bin/python - "$root/mdm_assets/text_store/gates.json" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
need = ['noise.test_N0', 'noise.test_N1', 'noise.test_N2', 'noise.test_N3', 'noise.test_N4', 'noise.test_N5',
        'noise.test_N6', 'noise.N7_']
bad = [k for k, v in g.items() if k.startswith('noise.') and not v['passed']]
missing = [p for p in need if not any(k.startswith(p) for k in g)]
if bad or missing:
    sys.exit(f'E006 checks not passed: failed {bad}, never run {missing}')
print(f"{sum(k.startswith('noise.') for k in g)} E006 checks passed")
PY

sessions=${SESSIONS:-train eval tb}
want() { [[ " $sessions " == *" $1 "* ]]; }

mkdir -p "$mdm/$run/eval"
cd "$mdm"
if ! ls $run/model*.pt >/dev/null 2>&1; then   # fresh start: keep the code and store manifests this run started with
    rm -rf $run/code_snapshot && mkdir -p $run/code_snapshot/text_encoder $run/code_snapshot/text_tokens $run/code_snapshot/text_proj $run/code_snapshot/text_xattn $run/code_snapshot/noise_scale
    cp "$base"/*.py "$base"/*.sh "$root/experiments/tier0"/*.py $run/code_snapshot/
    cp "$root/experiments/text_encoder"/*.py "$root/experiments/text_encoder"/*.sh $run/code_snapshot/text_encoder/
    cp "$root/experiments/text_tokens"/*.py "$root/experiments/text_tokens"/*.sh $run/code_snapshot/text_tokens/
    cp "$root/experiments/text_proj"/*.py "$root/experiments/text_proj"/*.sh $run/code_snapshot/text_proj/
    cp "$root/experiments/text_xattn"/*.py "$root/experiments/text_xattn"/*.sh $run/code_snapshot/text_xattn/
    cp "$here"/*.py "$here"/*.sh $run/code_snapshot/noise_scale/
    cp "$root/scripts/motion_stats.py" "$root/experiments/visualize/sample_checkpoints.py" $run/code_snapshot/
    cp "$root/experiments/visualize/run_checks.py" $run/code_snapshot/
    cp $store/manifest.json $run/code_snapshot/text_store_manifest.json
    cp $tokens/manifest.json $run/code_snapshot/text_tokens_manifest.json
    git -C "$root" rev-parse HEAD > $run/code_snapshot/commit.txt
    git -C "$root" status --short > $run/code_snapshot/git_status.txt
fi

if ! want train; then :
elif ! tmux has-session -t e006-train 2>/dev/null; then
    # Restart up to 5 times after a crash; each restart resumes from the newest checkpoint.
    tmux new-session -d -s e006-train "cd $mdm && export TQDM_MININTERVAL=30 && \
        for try in 1 2 3 4 5 6; do \
            .venv/bin/python $base/train_instrumented.py $train_args >> $run/train.stdout.log 2>> $run/train.stderr.log && break; \
            echo \"\$(date '+%F %T') training exited with an error (try \$try), see $run/train.stderr.log\" | tee -a $run/restarts.log; \
            sleep 60; \
        done; echo 'training session finished'; exec bash"
    echo "started tmux session e006-train"
else
    echo "e006-train already running"
fi

if ! want eval; then :
elif ! tmux has-session -t e006-eval 2>/dev/null; then
    # Evaluate checkpoints as they appear (lean schedule, Meeting 06 section 1b), then the post-run steps.
    tmux new-session -d -s e006-eval "cd $mdm && \
        until [ -f $run/args.json ]; do sleep 10; done; \
        .venv/bin/python $base/watch.py --run $run --num_steps $steps --schedule lean 2>&1 | tee -a $run/eval/watch.log; \
        bash $here/after_run.sh 2>&1 | tee -a $run/eval/after_run.log; exec bash"
    echo "started tmux session e006-eval"
else
    echo "e006-eval already running"
fi

if ! want tb; then :
elif ! tmux has-session -t e006-tb 2>/dev/null; then
    tmux new-session -d -s e006-tb "cd $mdm && .venv/bin/tensorboard --port 6011 \
        --logdir_spec E005d:save/E005d_qwen4b_xattn,E006:$run; exec bash"
    echo "started tmux session e006-tb (http://localhost:6011)"
else
    echo "e006-tb already running"
fi
echo "logs: $mdm/$run/{train.stdout.log,train_log.jsonl,eval/watch.log,eval/after_run.log}"
