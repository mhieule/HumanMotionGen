#!/usr/bin/env bash
# E005c P7: 200-step training runs, E005b (current code) vs E005c, same seed and data. Run from baselines/mdm (~6 min):
#     bash ../../experiments/text_proj/check_equivalence.sh
# PASS = the first logged losses agree (same function at step 0, same batch and noise) and E005c keeps >= 80% of
# E005b's steps/s. Later losses may drift apart: the projections start training at step 1.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
py=.venv/bin/python
out=save/_eq_e005c
S=$root/mdm_assets/text_store/qwen3-emb-4b
common="--overwrite --dataset humanml --diffusion_steps 50 --num_steps 200 --save_interval 200 --log_interval 10 \
--train_platform_type TensorboardPlatform --use_ema --seed 10"
export DIFFUSION_TRAINING_TEST=1
mkdir -p $out
run() { local name=$1; shift; [ -f $out/$name/model000000200.pt ] || "$@" --save_dir $out/$name $common > $out/$name.log 2>&1; }
run e005b $py $root/experiments/baseline/train_instrumented.py --text_store $S/pca512 --text_tokens $S/tokens/pca512
run e005c $py $root/experiments/baseline/train_instrumented.py --text_store $S/raw --text_tokens $S/tokens/raw --text_proj learned

$py - "$root" <<'PY'
import json, re, sys, time
root, out = sys.argv[1], 'save/_eq_e005c'
def losses(n): return [float(x) for x in re.findall(r'step\[\d+\]: loss\[([\d.]+)\]', open(f'{out}/{n}.log').read())]
def speed(n):
    rows = [json.loads(l) for l in open(f'{out}/{n}/train_log.jsonl') if l.strip()][1:]
    rows = rows[len(rows) // 2:]
    return sum(r['steps_per_sec'] for r in rows) / len(rows), max(r.get('gpu_mem_gb', 0) for r in rows)
b, c = losses('e005b'), losses('e005c')
d0 = abs(b[0] - c[0]); dmax = max(abs(x - y) for x, y in zip(b, c))
(sb, mb), (sc, mc) = speed('e005b'), speed('e005c')
ok = d0 < 1e-3 and sc / sb > 0.8
print(f'losses e005b {b[:3]} ... {b[-2:]}\n       e005c {c[:3]} ... {c[-2:]}')
print(f'first logged loss diff {d0:.1e}, max over 200 steps {dmax:.1e}')
print(f'speed {sc:.2f} vs {sb:.2f} steps/s ({sc / sb - 1:+.0%}), GPU memory {mc:.2f} vs {mb:.2f} GB')
print('P7:', 'PASS' if ok else 'FAIL')
g = f'{root}/mdm_assets/text_store/gates.json'; gates = json.load(open(g))
gates['proj.P7_training_and_speed'] = dict(passed=ok, at=time.strftime('%Y-%m-%d %H:%M:%S'), detail=
    f'first loss diff {d0:.1e} (max {dmax:.1e} over 200 steps); {sc:.2f} vs {sb:.2f} steps/s; GPU mem {mc:.2f} vs {mb:.2f} GB')
json.dump(gates, open(g, 'w'), indent=1)
sys.exit(0 if ok else 1)
PY
