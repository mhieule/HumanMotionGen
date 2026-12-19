#!/usr/bin/env bash
# E006 N7: 200-step training runs, same seed and data. Run from baselines/mdm (~10 min):
#     bash ../../experiments/noise_scale/check_speed.sh
# PASS = (a) --noise_scale 1 reproduces E005d's losses exactly (off = unchanged, also through the trainer),
#        (b) s=5 trains (finite losses) and keeps >= 90% of E005d's steps/s.
# s=5 losses are data-space x0 MSE at a 25x lower SNR, so they are expected to be higher than E005d's.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
py=.venv/bin/python
out=save/_eq_e006
S=$root/mdm_assets/text_store/qwen3-emb-4b
common="--overwrite --dataset humanml --diffusion_steps 50 --num_steps 200 --save_interval 200 --log_interval 10 \
--train_platform_type TensorboardPlatform --use_ema --seed 10 --text_store $S/pca512 --text_tokens $S/tokens/pca512 --text_xattn"
export DIFFUSION_TRAINING_TEST=1
mkdir -p $out
run() { local name=$1; shift; [ -f $out/$name/model000000200.pt ] || "$@" --save_dir $out/$name $common > $out/$name.log 2>&1; }
run e005d $py $root/experiments/baseline/train_instrumented.py
run s1 $py $root/experiments/baseline/train_instrumented.py --noise_scale 1
run s5 $py $root/experiments/baseline/train_instrumented.py --noise_scale 5

$py - "$root" <<'PY'
import json, math, re, sys, time
root, out = sys.argv[1], 'save/_eq_e006'
def losses(n): return [float(x) for x in re.findall(r'step\[\d+\]: loss\[([\d.]+)\]', open(f'{out}/{n}.log').read())]
def speed(n):
    rows = [json.loads(l) for l in open(f'{out}/{n}/train_log.jsonl') if l.strip()][1:]
    rows = rows[len(rows) // 2:]
    return sum(r['steps_per_sec'] for r in rows) / len(rows)
d, s1, s5 = losses('e005d'), losses('s1'), losses('s5')
sd, ss = speed('e005d'), speed('s5')
same = d == s1 and len(d) > 0
ok = same and all(math.isfinite(x) for x in s5) and ss / sd >= 0.9
print(f'losses e005d {d[:3]} ... {d[-2:]}\n       s=1   {s1[:3]} ... {s1[-2:]}  identical: {same}\n       s=5   {s5[:3]} ... {s5[-2:]}')
print(f'speed s=5 {ss:.2f} vs {sd:.2f} steps/s ({ss / sd - 1:+.0%})')
print('N7:', 'PASS' if ok else 'FAIL')
g = f'{root}/mdm_assets/text_store/gates.json'; gates = json.load(open(g))
gates['noise.N7_training_and_speed'] = dict(passed=ok, at=time.strftime('%Y-%m-%d %H:%M:%S'), detail=
    f's=1 losses identical to E005d: {same}; s=5 loss at step 200 {s5[-1]:.4f} (E005d {d[-1]:.4f}); {ss:.2f} vs {sd:.2f} steps/s')
json.dump(gates, open(g, 'w'), indent=1)
sys.exit(0 if ok else 1)
PY
