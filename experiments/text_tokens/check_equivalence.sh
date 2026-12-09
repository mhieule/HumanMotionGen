#!/usr/bin/env bash
# E005b G1 + G6. Run from baselines/mdm (~15 min):  bash ../../experiments/text_tokens/check_equivalence.sh
# G1: with --text_tokens off, the new code trains exactly like E005's code (git commit given as $1, default
#     HEAD = the code E005 ran with + later unrelated commits). 200-step runs, step-200 weights and losses:
#       e005_a, e005_b   E005's code from git (b = the GPU's own run-to-run noise)
#       new_off          working-tree code, same E005 arguments
#       new_on           working-tree code + --text_tokens (reported, and timed for G6)
#     PASS = new_off is no further from e005_a than e005_b is (3x margin on weights, 5e-5 on losses).
# G6: steps/s and GPU memory of new_on vs new_off, from train_log.jsonl.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
ref=${1:-HEAD}
py=.venv/bin/python
out=save/_eq_e005b
store=$root/mdm_assets/text_store
common="--overwrite --dataset humanml --diffusion_steps 50 --num_steps 200 --save_interval 200 --log_interval 10 \
--train_platform_type TensorboardPlatform --use_ema --seed 10 --text_store $store/qwen3-emb-4b/pca512"
export DIFFUSION_TRAINING_TEST=1   # MDM's own hook: return after the first checkpoint past step 0

mkdir -p $out
old=$out/code_$ref
if [ ! -d $old ]; then
    mkdir -p $old && git -C "$root" archive "$ref" experiments/baseline experiments/text_encoder experiments/tier0 | tar -x -C $old
fi
run() {  # name, command...; skipped if its checkpoint is already there
    local name=$1; shift
    [ -f $out/$name/model000000200.pt ] || "$@" --save_dir $out/$name $common > $out/$name.log 2>&1
}
run e005_a  $py $old/experiments/baseline/train_instrumented.py
run e005_b  $py $old/experiments/baseline/train_instrumented.py
run new_off $py $root/experiments/baseline/train_instrumented.py
run new_on  $py $root/experiments/baseline/train_instrumented.py --text_tokens $store/qwen3-emb-4b/tokens/pca512

$py - "$root" <<'PY'
import json, re, sys, time, torch
root, out = sys.argv[1], 'save/_eq_e005b'
skip = ('text_store_sha', 'text_tokens_sha')
def weights(name):
    sd = torch.load(f'{out}/{name}/model000000200.pt', map_location='cpu')
    sd = sd['model'] if 'model' in sd else sd
    return {k: v for k, v in sd.items() if k not in skip}
def losses(name):
    return [float(x) for x in re.findall(r'step\[\d+\]: loss\[([\d.]+)\]', open(f'{out}/{name}.log').read())]
def speed(name):
    rows = [json.loads(l) for l in open(f'{out}/{name}/train_log.jsonl') if l.strip()]
    rows = rows[len(rows) // 2:]  # skip warm-up
    return sum(r['steps_per_sec'] for r in rows) / len(rows), max(r.get('gpu_mem_gb', 0) for r in rows)
ref, ref_l = weights('e005_a'), losses('e005_a')
print(f'{len(ref)} tensors, {len(ref_l)} logged losses')
diff = {}
for name in ['e005_b', 'new_off']:
    w, l = weights(name), losses(name)
    assert w.keys() == ref.keys(), name
    diff[name] = (max((w[k].float() - ref[k].float()).abs().max().item() for k in ref),
                  max(abs(a - b) for a, b in zip(l, ref_l)))
    print(f'{name:8s} vs e005_a: max |weight diff| = {diff[name][0]:.3e}, max |loss diff| = {diff[name][1]:.3e}')
on_l = losses('new_on')
print(f'new_on  losses: {on_l[:3]} ... {on_l[-3:]} (e005_a: {ref_l[-3:]})')
fw, fl = diff['e005_b']
ok = diff['new_off'][0] <= 3 * max(fw, 1e-6) and diff['new_off'][1] <= max(3 * fl, 5e-5)
(s_off, m_off), (s_on, m_on) = speed('new_off'), speed('new_on')
print('G1:', 'PASS, tokens off trains like E005' if ok else 'FAIL')
print(f'G6: {s_on:.2f} vs {s_off:.2f} steps/s ({s_on / s_off - 1:+.0%}), GPU memory {m_on:.2f} vs {m_off:.2f} GB')
g = f'{root}/mdm_assets/text_store/gates.json'
gates = json.load(open(g))
now = time.strftime('%Y-%m-%d %H:%M:%S')
gates['tokens.G1_off_equals_e005'] = dict(passed=ok, at=now, detail=
    f"new_off {diff['new_off'][0]:.2e} / loss {diff['new_off'][1]:.1e}; GPU noise (e005_b) {fw:.2e} / {fl:.1e}")
gates['tokens.G6_speed'] = dict(passed=s_on / s_off > 0.7, at=now, detail=
    f'tokens on {s_on:.2f} steps/s vs off {s_off:.2f} ({s_on / s_off - 1:+.0%}); GPU mem {m_on:.2f} vs {m_off:.2f} GB')
json.dump(gates, open(g, 'w'), indent=1)
sys.exit(0 if ok else 1)
PY
