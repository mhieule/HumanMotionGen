#!/usr/bin/env bash
# E005d: E005b with the word tokens moved out of the encoder sequence into a cross-attention block in each of
# the 8 layers (--text_xattn; LingBot-World / Wan block order: self-attention -> text cross-attention -> FFN),
# 200k steps, lean evaluation schedule. Everything else is E005b (PCA-512 stores, pooled vector in cond).
# Starts (or resumes) training, the checkpoint evaluator and TensorBoard in tmux sessions. Safe to re-run:
# a live session is left alone, training resumes from the newest checkpoint, finished evaluations are skipped.
#     experiments/text_xattn/run_e005d.sh                  # start / resume all three sessions
#     experiments/text_xattn/status.sh                     # where is it? (any time)
#     tmux attach -t e005d-train | e005d-eval | e005d-tb   # watch (detach: Ctrl-b d)
# TensorBoard with E005b overlaid: http://localhost:6010 (from elsewhere: ssh -L 6010:localhost:6010 <host>)
# Design: docs/superpowers/specs/2026-12-13-e005d-text-cross-attention-design.md
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mdm=$root/baselines/mdm
base=$root/experiments/baseline
run=save/E005d_qwen4b_xattn
steps=200000
store=$root/mdm_assets/text_store/qwen3-emb-4b/pca512
tokens=$root/mdm_assets/text_store/qwen3-emb-4b/tokens/pca512

# E005b's training arguments unchanged, plus --text_xattn.
train_args="--save_dir $run --overwrite --dataset humanml --diffusion_steps 50 --seed 10 \
--num_steps $steps --save_interval 5000 --log_interval 100 --use_ema \
--train_platform_type TensorboardPlatform --text_store $store --text_tokens $tokens --text_xattn"

# Refuse to start unless every E005d check passed (test_text_xattn.py, check_speed.sh)
# and E005b's own checks still pass with the changed code (test_text_tokens.py).
$mdm/.venv/bin/python - "$root/mdm_assets/text_store/gates.json" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
need = ['xattn.test_X0', 'xattn.test_X1', 'xattn.test_X2', 'xattn.test_X3', 'xattn.test_X4', 'xattn.test_X5', 'xattn.test_X6', 'xattn.X7_',
        'tokens.test_G2', 'tokens.test_G4', 'tokens.test_G5', 'tokens.test_G7']
bad = [k for k, v in g.items() if k.startswith(('xattn.', 'tokens.test')) and not v['passed']]
missing = [p for p in need if not any(k.startswith(p) for k in g)]
if bad or missing:
    sys.exit(f'E005d checks not passed: failed {bad}, never run {missing}')
print(f"{sum(k.startswith('xattn.') for k in g)} E005d checks passed (+ E005b's)")
PY

sessions=${SESSIONS:-train eval tb}
want() { [[ " $sessions " == *" $1 "* ]]; }

mkdir -p "$mdm/$run/eval"
cd "$mdm"
if ! ls $run/model*.pt >/dev/null 2>&1; then   # fresh start: keep the code and store manifests this run started with
    rm -rf $run/code_snapshot && mkdir -p $run/code_snapshot/text_encoder $run/code_snapshot/text_tokens $run/code_snapshot/text_proj $run/code_snapshot/text_xattn
    cp "$base"/*.py "$base"/*.sh "$root/experiments/tier0"/*.py $run/code_snapshot/
    cp "$root/experiments/text_encoder"/*.py "$root/experiments/text_encoder"/*.sh $run/code_snapshot/text_encoder/
    cp "$root/experiments/text_tokens"/*.py "$root/experiments/text_tokens"/*.sh $run/code_snapshot/text_tokens/
    cp "$root/experiments/text_proj"/*.py "$root/experiments/text_proj"/*.sh $run/code_snapshot/text_proj/
    cp "$here"/*.py "$here"/*.sh $run/code_snapshot/text_xattn/
    cp "$root/experiments/visualize/run_checks.py" $run/code_snapshot/
    cp $store/manifest.json $run/code_snapshot/text_store_manifest.json
    cp $tokens/manifest.json $run/code_snapshot/text_tokens_manifest.json
    git -C "$root" rev-parse HEAD > $run/code_snapshot/commit.txt
    git -C "$root" status --short > $run/code_snapshot/git_status.txt
fi

if ! want train; then :
elif ! tmux has-session -t e005d-train 2>/dev/null; then
    # Restart up to 5 times after a crash; each restart resumes from the newest checkpoint.
    tmux new-session -d -s e005d-train "cd $mdm && export TQDM_MININTERVAL=30 && \
        for try in 1 2 3 4 5 6; do \
            .venv/bin/python $base/train_instrumented.py $train_args >> $run/train.stdout.log 2>> $run/train.stderr.log && break; \
            echo \"\$(date '+%F %T') training exited with an error (try \$try), see $run/train.stderr.log\" | tee -a $run/restarts.log; \
            sleep 60; \
        done; echo 'training session finished'; exec bash"
    echo "started tmux session e005d-train"
else
    echo "e005d-train already running"
fi

if ! want eval; then :
elif ! tmux has-session -t e005d-eval 2>/dev/null; then
    # Evaluate checkpoints as they appear (lean schedule, Meeting 06 section 1b), then the post-run steps.
    tmux new-session -d -s e005d-eval "cd $mdm && \
        until [ -f $run/args.json ]; do sleep 10; done; \
        .venv/bin/python $base/watch.py --run $run --num_steps $steps --schedule lean 2>&1 | tee -a $run/eval/watch.log; \
        bash $here/after_run.sh 2>&1 | tee -a $run/eval/after_run.log; exec bash"
    echo "started tmux session e005d-eval"
else
    echo "e005d-eval already running"
fi

if ! want tb; then :
elif ! tmux has-session -t e005d-tb 2>/dev/null; then
    tmux new-session -d -s e005d-tb "cd $mdm && .venv/bin/tensorboard --port 6010 \
        --logdir_spec E005b:save/E005b_qwen4b_tokens,E005d:$run; exec bash"
    echo "started tmux session e005d-tb (http://localhost:6010)"
else
    echo "e005d-tb already running"
fi
echo "logs: $mdm/$run/{train.stdout.log,train_log.jsonl,eval/watch.log,eval/after_run.log}"
