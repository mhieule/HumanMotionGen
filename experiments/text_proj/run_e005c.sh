#!/usr/bin/env bash
# E005c: E005b with both PCA projections replaced by learned Linear 2560->512 layers that start AT the PCA map
# (raw stores + --text_proj learned), 200k steps, new lean evaluation schedule. Everything else is E005b.
# Starts (or resumes) training, the checkpoint evaluator and TensorBoard in tmux sessions. Safe to re-run:
# a live session is left alone, training resumes from the newest checkpoint, finished evaluations are skipped.
#     experiments/text_tokens/run_e005c.sh                 # start / resume all three sessions
#     experiments/text_proj/status.sh                    # where is it? (any time)
#     tmux attach -t e005c-train | e005c-eval | e005c-tb   # watch (detach: Ctrl-b d)
# TensorBoard with E003, E005 and E005b overlaid: http://localhost:6009 (from elsewhere: ssh -L 6009:localhost:6009 <host>)
# Design: docs/superpowers/specs/2026-12-09-e005c-qwen-token-text-design.md
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mdm=$root/baselines/mdm
base=$root/experiments/baseline
run=save/E005c_qwen4b_learnedproj
steps=200000
store=$root/mdm_assets/text_store/qwen3-emb-4b/raw
tokens=$root/mdm_assets/text_store/qwen3-emb-4b/tokens/raw

# E005's training arguments unchanged, plus the token store.
train_args="--save_dir $run --overwrite --dataset humanml --diffusion_steps 50 --seed 10 \
--num_steps $steps --save_interval 5000 --log_interval 100 --use_ema \
--train_platform_type TensorboardPlatform --text_store $store --text_tokens $tokens --text_proj learned"

# Refuse to start a fresh run unless every E005c check passed (test_text_proj.py, check_equivalence.sh)
# and E005b's own checks still pass with the changed code (test_text_tokens.py).
$mdm/.venv/bin/python - "$root/mdm_assets/text_store/gates.json" <<'PY'
import json, sys
g = json.load(open(sys.argv[1]))
need = ['proj.test_P1', 'proj.test_P2', 'proj.test_P3', 'proj.test_P4', 'proj.test_P5', 'proj.test_P6', 'proj.P7_',
        'tokens.test_G2', 'tokens.test_G4', 'tokens.test_G5', 'tokens.test_G7']
bad = [k for k, v in g.items() if k.startswith(('proj.', 'tokens.test')) and not v['passed']]
missing = [p for p in need if not any(k.startswith(p) for k in g)]
if bad or missing:
    sys.exit(f'E005c checks not passed: failed {bad}, never run {missing}')
print(f"{sum(k.startswith('proj.') for k in g)} E005c checks passed (+ E005b's)")
PY

sessions=${SESSIONS:-train eval tb}
want() { [[ " $sessions " == *" $1 "* ]]; }

mkdir -p "$mdm/$run/eval"
cd "$mdm"
if ! ls $run/model*.pt >/dev/null 2>&1; then   # fresh start: keep the code and store manifests this run started with
    rm -rf $run/code_snapshot && mkdir -p $run/code_snapshot/text_encoder $run/code_snapshot/text_tokens $run/code_snapshot/text_proj
    cp "$base"/*.py "$base"/*.sh "$root/experiments/tier0"/*.py $run/code_snapshot/
    cp "$root/experiments/text_encoder"/*.py "$root/experiments/text_encoder"/*.sh $run/code_snapshot/text_encoder/
    cp "$root/experiments/text_tokens"/*.py "$root/experiments/text_tokens"/*.sh $run/code_snapshot/text_tokens/
    cp "$here"/*.py "$here"/*.sh $run/code_snapshot/text_proj/
    cp "$root/experiments/visualize/run_checks.py" $run/code_snapshot/
    cp $store/manifest.json $run/code_snapshot/text_store_manifest.json
    cp $tokens/manifest.json $run/code_snapshot/text_tokens_manifest.json
    git -C "$root" rev-parse HEAD > $run/code_snapshot/commit.txt
    git -C "$root" status --short > $run/code_snapshot/git_status.txt
fi

if ! want train; then :
elif ! tmux has-session -t e005c-train 2>/dev/null; then
    # Restart up to 5 times after a crash; each restart resumes from the newest checkpoint.
    tmux new-session -d -s e005c-train "cd $mdm && export TQDM_MININTERVAL=30 && \
        for try in 1 2 3 4 5 6; do \
            .venv/bin/python $base/train_instrumented.py $train_args >> $run/train.stdout.log 2>> $run/train.stderr.log && break; \
            echo \"\$(date '+%F %T') training exited with an error (try \$try), see $run/train.stderr.log\" | tee -a $run/restarts.log; \
            sleep 60; \
        done; echo 'training session finished'; exec bash"
    echo "started tmux session e005c-train"
else
    echo "e005c-train already running"
fi

if ! want eval; then :
elif ! tmux has-session -t e005c-eval 2>/dev/null; then
    # Evaluate checkpoints as they appear (lean schedule, Meeting 06 section 1b), then the post-run steps.
    tmux new-session -d -s e005c-eval "cd $mdm && \
        until [ -f $run/args.json ]; do sleep 10; done; \
        .venv/bin/python $base/watch.py --run $run --num_steps $steps --schedule lean 2>&1 | tee -a $run/eval/watch.log; \
        bash $here/after_run.sh 2>&1 | tee -a $run/eval/after_run.log; exec bash"
    echo "started tmux session e005c-eval"
else
    echo "e005c-eval already running"
fi

if ! want tb; then :
elif ! tmux has-session -t e005c-tb 2>/dev/null; then
    tmux new-session -d -s e005c-tb "cd $mdm && .venv/bin/tensorboard --port 6009 \
        --logdir_spec E005b:save/E005b_qwen4b_tokens,E005c:$run; exec bash"
    echo "started tmux session e005c-tb (http://localhost:6009)"
else
    echo "e005c-tb already running"
fi
echo "logs: $mdm/$run/{train.stdout.log,train_log.jsonl,eval/watch.log,eval/after_run.log}"
