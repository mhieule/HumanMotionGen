#!/usr/bin/env bash
# E005: MDM-50 with Qwen3-Embedding-4B text vectors (PCA-512) instead of CLIP, 200k steps; E003 otherwise.
# Starts (or resumes) training, the checkpoint evaluator and TensorBoard in tmux sessions. Safe to re-run:
# a live session is left alone, training resumes from the newest checkpoint, finished evaluations are skipped.
#     experiments/text_encoder/run_e005.sh              # start / resume all three sessions
#     experiments/text_encoder/status.sh                # where is it? (any time)
#     tmux attach -t e005-train | e005-eval | e005-tb   # watch (detach: Ctrl-b d)
# TensorBoard with E003 and E005 overlaid: http://localhost:6007 (from elsewhere: ssh -L 6007:localhost:6007 <host>)
# Design: docs/superpowers/specs/2026-12-03-e005-qwen-text-encoder-design.md
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mdm=$root/baselines/mdm
base=$root/experiments/baseline
run=save/E005_qwen4b_text
steps=200000
store=$root/mdm_assets/text_store/qwen3-emb-4b/pca512

# E003's training arguments unchanged (released recipe), plus the text store and 200k steps.
train_args="--save_dir $run --overwrite --dataset humanml --diffusion_steps 50 --seed 10 \
--num_steps $steps --save_interval 5000 --log_interval 100 --use_ema \
--train_platform_type TensorboardPlatform --text_store $store"

# Refuse to start a fresh run unless every check passed (G1-G6: test_*.py, check_equivalence.sh).
$mdm/.venv/bin/python - "$root/mdm_assets/text_store/gates.json" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
need = ['store.', 'text_store.', 'coverage.', 'equivalence.']
bad = [k for k, v in g.items() if not v['passed']]
missing = [p for p in need if not any(k.startswith(p) for k in g)]
if bad or missing:
    sys.exit(f'checks not passed: failed {bad}, never run {missing}')
print(f'{len(g)} checks passed')
PY

sessions=${SESSIONS:-train eval tb}
want() { [[ " $sessions " == *" $1 "* ]]; }

mkdir -p "$mdm/$run/eval"
cd "$mdm"
if ! ls $run/model*.pt >/dev/null 2>&1; then   # fresh start: keep the code and store manifest this run started with
    rm -rf $run/code_snapshot && mkdir -p $run/code_snapshot/text_encoder
    cp "$base"/*.py "$base"/*.sh "$root/experiments/tier0"/*.py $run/code_snapshot/
    cp "$here"/*.py "$here"/*.sh $run/code_snapshot/text_encoder/
    cp $store/manifest.json $run/code_snapshot/text_store_manifest.json
    git -C "$root" rev-parse HEAD > $run/code_snapshot/commit.txt
fi

if ! want train; then :
elif ! tmux has-session -t e005-train 2>/dev/null; then
    # Restart up to 5 times after a crash; each restart resumes from the newest checkpoint.
    tmux new-session -d -s e005-train "cd $mdm && export TQDM_MININTERVAL=30 && \
        for try in 1 2 3 4 5 6; do \
            .venv/bin/python $base/train_instrumented.py $train_args >> $run/train.stdout.log 2>> $run/train.stderr.log && break; \
            echo \"\$(date '+%F %T') training exited with an error (try \$try), see $run/train.stderr.log\" | tee -a $run/restarts.log; \
            sleep 60; \
        done; echo 'training session finished'; exec bash"
    echo "started tmux session e005-train"
else
    echo "e005-train already running"
fi

if ! want eval; then :
elif ! tmux has-session -t e005-eval 2>/dev/null; then
    # Evaluate checkpoints as they appear (same schedule as E003 up to 200k), then the post-run steps.
    tmux new-session -d -s e005-eval "cd $mdm && \
        until [ -f $run/args.json ]; do sleep 10; done; \
        .venv/bin/python $base/watch.py --run $run --num_steps $steps 2>&1 | tee -a $run/eval/watch.log; \
        bash $here/after_run.sh 2>&1 | tee -a $run/eval/after_run.log; exec bash"
    echo "started tmux session e005-eval"
else
    echo "e005-eval already running"
fi

if ! want tb; then :
elif ! tmux has-session -t e005-tb 2>/dev/null; then
    tmux new-session -d -s e005-tb "cd $mdm && .venv/bin/tensorboard --port 6007 \
        --logdir_spec E003:save/E003_mdm50_baseline,E005:$run; exec bash"
    echo "started tmux session e005-tb (http://localhost:6007)"
else
    echo "e005-tb already running"
fi
echo "logs: $mdm/$run/{train.stdout.log,train_log.jsonl,eval/watch.log,eval/after_run.log}"
