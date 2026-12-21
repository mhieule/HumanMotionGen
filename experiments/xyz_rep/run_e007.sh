#!/usr/bin/env bash
# E007: E006 (E005d + noise scale s=5) on absolute XYZ joint positions (--motion_rep xyz: the network sees
# normalised global joint positions 22x3; training converts the 263-D batch on the GPU, sampling converts back
# with HumanML3D's IK, so every evaluation script is unchanged). 200k steps, lean evaluation schedule.
# Everything else is E006 (same text path, seed, data order; input/output layers are 66 wide instead of 263).
# Starts (or resumes) training, the checkpoint evaluator and TensorBoard in tmux sessions. Safe to re-run:
# a live session is left alone, training resumes from the newest checkpoint, finished evaluations are skipped.
#     experiments/xyz_rep/run_e007.sh                   # start / resume all three sessions
#     experiments/xyz_rep/status.sh                     # where is it? (any time)
#     tmux attach -t e007-train | e007-eval | e007-tb   # watch (detach: Ctrl-b d)
# TensorBoard with E006 and E005d overlaid: http://localhost:6012 (from elsewhere: ssh -L 6012:localhost:6012 <host>)
# Design: docs/superpowers/specs/2026-12-16-e007-noise-scale-design.md
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mdm=$root/baselines/mdm
base=$root/experiments/baseline
run=save/E007_xyz_s5
steps=200000
store=$root/mdm_assets/text_store/qwen3-emb-4b/pca512
tokens=$root/mdm_assets/text_store/qwen3-emb-4b/tokens/pca512

# E006's training arguments unchanged, plus --motion_rep xyz.
train_args="--save_dir $run --overwrite --dataset humanml --diffusion_steps 50 --seed 10 \
--num_steps $steps --save_interval 5000 --log_interval 100 --use_ema \
--train_platform_type TensorboardPlatform --text_store $store --text_tokens $tokens --text_xattn --noise_scale 5 --motion_rep xyz"

# Refuse to start unless every E007 check passed (test_motion_rep.py, floor_check.py, check_speed.sh) and the
# E006 checks still pass (the noise-scale wrapper is inside ours).
$mdm/.venv/bin/python - "$root/mdm_assets/text_store/gates.json" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
need = ['xyz.test_X0', 'xyz.test_X1', 'xyz.test_X2', 'xyz.test_X3lite', 'xyz.test_X3b', 'xyz.test_X4_',
        'xyz.test_X4b', 'xyz.test_X5', 'xyz.test_X6', 'xyz.test_ik_failure', 'xyz.X3_floor', 'xyz.X7_',
        'noise.test_N0', 'noise.test_N2', 'noise.test_N3', 'noise.test_N6']
bad = [k for k, v in g.items() if k.startswith(('xyz.', 'noise.')) and not v['passed']]
missing = [p for p in need if not any(k.startswith(p) for k in g)]
if bad or missing:
    sys.exit(f'E007 checks not passed: failed {bad}, never run {missing}')
print(f"{sum(k.startswith('xyz.') for k in g)} E007 checks passed")
PY

sessions=${SESSIONS:-train eval tb}
want() { [[ " $sessions " == *" $1 "* ]]; }

mkdir -p "$mdm/$run/eval"
cd "$mdm"
if ! ls $run/model*.pt >/dev/null 2>&1; then   # fresh start: keep the code and store manifests this run started with
    rm -rf $run/code_snapshot && mkdir -p $run/code_snapshot/text_encoder $run/code_snapshot/text_tokens $run/code_snapshot/text_proj $run/code_snapshot/text_xattn $run/code_snapshot/noise_scale $run/code_snapshot/xyz_rep
    cp "$base"/*.py "$base"/*.sh "$root/experiments/tier0"/*.py $run/code_snapshot/
    cp "$root/experiments/text_encoder"/*.py "$root/experiments/text_encoder"/*.sh $run/code_snapshot/text_encoder/
    cp "$root/experiments/text_tokens"/*.py "$root/experiments/text_tokens"/*.sh $run/code_snapshot/text_tokens/
    cp "$root/experiments/text_proj"/*.py "$root/experiments/text_proj"/*.sh $run/code_snapshot/text_proj/
    cp "$root/experiments/text_xattn"/*.py "$root/experiments/text_xattn"/*.sh $run/code_snapshot/text_xattn/
    cp "$root/experiments/noise_scale"/*.py "$root/experiments/noise_scale"/*.sh $run/code_snapshot/noise_scale/
    cp "$here"/*.py "$here"/*.sh $run/code_snapshot/xyz_rep/
    cp "$root/mdm_assets/xyz/manifest.json" $run/code_snapshot/xyz_stats_manifest.json
    cp "$root/scripts/motion_stats.py" "$root/experiments/visualize/sample_checkpoints.py" $run/code_snapshot/
    cp "$root/experiments/visualize/run_checks.py" $run/code_snapshot/
    cp $store/manifest.json $run/code_snapshot/text_store_manifest.json
    cp $tokens/manifest.json $run/code_snapshot/text_tokens_manifest.json
    git -C "$root" rev-parse HEAD > $run/code_snapshot/commit.txt
    git -C "$root" status --short > $run/code_snapshot/git_status.txt
fi

if ! want train; then :
elif ! tmux has-session -t e007-train 2>/dev/null; then
    # Restart up to 5 times after a crash; each restart resumes from the newest checkpoint.
    tmux new-session -d -s e007-train "cd $mdm && export TQDM_MININTERVAL=30 && \
        for try in 1 2 3 4 5 6; do \
            .venv/bin/python $base/train_instrumented.py $train_args >> $run/train.stdout.log 2>> $run/train.stderr.log && break; \
            echo \"\$(date '+%F %T') training exited with an error (try \$try), see $run/train.stderr.log\" | tee -a $run/restarts.log; \
            sleep 60; \
        done; echo 'training session finished'; exec bash"
    echo "started tmux session e007-train"
else
    echo "e007-train already running"
fi

if ! want eval; then :
elif ! tmux has-session -t e007-eval 2>/dev/null; then
    # Evaluate checkpoints as they appear (lean schedule, Meeting 06 section 1b), then the post-run steps.
    tmux new-session -d -s e007-eval "cd $mdm && \
        until [ -f $run/args.json ]; do sleep 10; done; \
        .venv/bin/python $base/watch.py --run $run --num_steps $steps --schedule lean 2>&1 | tee -a $run/eval/watch.log; \
        bash $here/after_run.sh 2>&1 | tee -a $run/eval/after_run.log; exec bash"
    echo "started tmux session e007-eval"
else
    echo "e007-eval already running"
fi

if ! want tb; then :
elif ! tmux has-session -t e007-tb 2>/dev/null; then
    tmux new-session -d -s e007-tb "cd $mdm && .venv/bin/tensorboard --port 6012 \
        --logdir_spec E005d:save/E005d_qwen4b_xattn,E006:save/E006_noise_scale5,E007:$run; exec bash"
    echo "started tmux session e007-tb (http://localhost:6012)"
else
    echo "e007-tb already running"
fi
echo "logs: $mdm/$run/{train.stdout.log,train_log.jsonl,eval/watch.log,eval/after_run.log}"
