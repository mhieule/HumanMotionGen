#!/usr/bin/env bash
# E007 X7: 200-step training runs (same seed and data) and one pass of every evaluation job on the result.
# Run from baselines/mdm, with nothing else on the GPU (~15 min):
#     bash ../../experiments/xyz_rep/check_speed.sh
# PASS = (a) E006's config and --motion_rep xyz both train with finite losses, (b) xyz keeps >= 90% of E006-config
#        steps/s, (c) on the xyz 200-step checkpoint the benchmark (eval_tier0, 1 rep, 96 motions), the prompt/order
#        checks and the held-out loss all run end to end, and the benchmark and checks report raw_* physics.
# The 200-step model is untrained: the numbers are meaningless, only that every job completes.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
py=.venv/bin/python
out=save/_eq_e007
S=$root/mdm_assets/text_store/qwen3-emb-4b
common="--overwrite --dataset humanml --diffusion_steps 50 --num_steps 200 --save_interval 200 --log_interval 10 \
--train_platform_type TensorboardPlatform --use_ema --seed 10 --text_store $S/pca512 --text_tokens $S/tokens/pca512 \
--text_xattn --noise_scale 5"
export DIFFUSION_TRAINING_TEST=1
mkdir -p $out
run() { local name=$1; shift; [ -f $out/$name/model000000200.pt ] || "$@" --save_dir $out/$name $common > $out/$name.log 2>&1; }
run e006cfg $py $root/experiments/baseline/train_instrumented.py
run xyz $py $root/experiments/baseline/train_instrumented.py --motion_rep xyz

ck=$out/xyz/model000000200.pt
[ -f $out/eval/bench.json ] || timeout 1800 $py $root/experiments/tier0/eval_tier0.py --model_path $ck --out_dir $out/eval --name bench \
    --split val --reps 1 --num_samples 96 --weights ema --scale 2.5 > $out/eval_bench.log 2>&1 || true
[ -f $out/xyz/checks/s000000200.json ] || timeout 1800 $py $root/experiments/visualize/run_checks.py --run $out/xyz --step 200 \
    > $out/eval_checks.log 2>&1 || true
[ -f $out/eval/val_loss.json ] || timeout 1800 $py $root/experiments/baseline/val_loss.py --model_path $ck --out $out/eval/val_loss.json \
    > $out/eval_valloss.log 2>&1 || true

$py - "$root" <<'PY'
import json, math, re, sys, time
from pathlib import Path
root, out = sys.argv[1], Path('save/_eq_e007')
def losses(n): return [float(x) for x in re.findall(r'step\[\d+\]: loss\[([\d.]+)\]', (out / f'{n}.log').read_text())]
def speed(n):
    rows = [json.loads(l) for l in (out / n / 'train_log.jsonl').read_text().splitlines() if l.strip()][1:]
    rows = rows[len(rows) // 2:]
    return sum(r['steps_per_sec'] for r in rows) / len(rows)
e, x = losses('e006cfg'), losses('xyz')
se, sx = speed('e006cfg'), speed('xyz')
train_ok = len(e) > 0 and len(x) > 0 and all(math.isfinite(v) for v in e + x) and sx / se >= 0.9
bench = out / 'eval/bench.json'
b = json.loads(bench.read_text()) if bench.exists() else {}
bm = b.get('metrics', {})
bench_ok = b.get('complete') and 'raw_bone_cm' in bm and 'ik_failures' in bm
chk = out / 'xyz/checks/s000000200.json'
c = json.loads(chk.read_text()) if chk.exists() else {}
checks_ok = c.get('complete') and 'raw_bone_cm' in c.get('physics', {})
vl_ok = (out / 'eval/val_loss.json').exists()
ok = bool(train_ok and bench_ok and checks_ok and vl_ok)
detail = (f'losses e006cfg {e[-1] if e else None} xyz {x[-1] if x else None}; {sx:.2f} vs {se:.2f} steps/s ({sx / se - 1:+.0%}); '
          f'bench complete {bool(b.get("complete"))} (FID {bm.get("fid", {}).get("mean")}, raw bone '
          f'{bm.get("raw_bone_cm", {}).get("mean")} cm, IK failures {bm.get("ik_failures", {}).get("mean")}, '
          f'{bm.get("sample_sec", {}).get("mean")} s sampling); checks complete {bool(c.get("complete"))} '
          f'(physics {c.get("physics")}); val_loss {vl_ok}')
print(detail)
print('X7:', 'PASS' if ok else 'FAIL')
g = Path(root) / 'mdm_assets/text_store/gates.json'; gates = json.loads(g.read_text())
gates['xyz.X7_training_speed_and_eval'] = dict(passed=ok, at=time.strftime('%Y-%m-%d %H:%M:%S'), detail=detail[:500])
g.write_text(json.dumps(gates, indent=1))
sys.exit(0 if ok else 1)
PY
