#!/usr/bin/env bash
# E005d X7: 200-step training runs, E005b vs E005d, same seed and data. Run from baselines/mdm (~6 min):
#     bash ../../experiments/text_xattn/check_speed.sh
# PASS = E005d trains (finite losses, same order of magnitude as E005b) and keeps >= 70% of E005b's steps/s.
# Losses are not expected to agree: the cross-attention blocks change the function from step 0.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
py=.venv/bin/python
out=save/_eq_e005d
S=$root/mdm_assets/text_store/qwen3-emb-4b
common="--overwrite --dataset humanml --diffusion_steps 50 --num_steps 200 --save_interval 200 --log_interval 10 \
--train_platform_type TensorboardPlatform --use_ema --seed 10 --text_store $S/pca512 --text_tokens $S/tokens/pca512"
export DIFFUSION_TRAINING_TEST=1
mkdir -p $out
run() { local name=$1; shift; [ -f $out/$name/model000000200.pt ] || "$@" --save_dir $out/$name $common > $out/$name.log 2>&1; }
run e005b $py $root/experiments/baseline/train_instrumented.py
run e005d $py $root/experiments/baseline/train_instrumented.py --text_xattn

$py - "$root" <<'PY'
import json, math, re, sys, time
root, out = sys.argv[1], 'save/_eq_e005d'
def losses(n): return [float(x) for x in re.findall(r'step\[\d+\]: loss\[([\d.]+)\]', open(f'{out}/{n}.log').read())]
def speed(n):
    rows = [json.loads(l) for l in open(f'{out}/{n}/train_log.jsonl') if l.strip()][1:]
    rows = rows[len(rows) // 2:]
    return sum(r['steps_per_sec'] for r in rows) / len(rows), max(r.get('gpu_mem_gb', 0) for r in rows)
b, d = losses('e005b'), losses('e005d')
(sb, mb), (sd, md) = speed('e005b'), speed('e005d')
ok = all(math.isfinite(x) for x in d) and d[-1] < 2 * b[-1] and sd / sb >= 0.7
print(f'losses e005b {b[:3]} ... {b[-2:]}\n       e005d {d[:3]} ... {d[-2:]}')
print(f'speed {sd:.2f} vs {sb:.2f} steps/s ({sd / sb - 1:+.0%}), GPU memory {md:.2f} vs {mb:.2f} GB')
print('X7:', 'PASS' if ok else 'FAIL')
g = f'{root}/mdm_assets/text_store/gates.json'; gates = json.load(open(g))
gates['xattn.X7_training_and_speed'] = dict(passed=ok, at=time.strftime('%Y-%m-%d %H:%M:%S'), detail=
    f'losses at step 200: {d[-1]:.4f} vs E005b {b[-1]:.4f}; {sd:.2f} vs {sb:.2f} steps/s; GPU mem {md:.2f} vs {mb:.2f} GB')
json.dump(gates, open(g, 'w'), indent=1)
sys.exit(0 if ok else 1)
PY
