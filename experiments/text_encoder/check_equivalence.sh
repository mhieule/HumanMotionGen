#!/usr/bin/env bash
# G4: does the --text_store path train like stock MDM when it is fed CLIP? Run from baselines/mdm (~10 min):
#     bash ../../experiments/text_encoder/check_equivalence.sh
# 200-step runs, then compare step-200 weights and logged losses with stock_a:
#   stock_a, stock_b  stock MDM (b = stock's own run-to-run noise on GPU)
#   clipstore         our launcher + --text_store <CLIP store> --use_ema (the E005 code path, CLIP numbers)
#   qwen              our launcher + --text_store <Qwen pca512 store> --use_ema (reported only: should differ)
# PASS = clipstore is no further from stock_a than stock_b is (3x margin on weights, 5 decimals of loss).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
py=.venv/bin/python
out=save/_eq_e005
store=$root/mdm_assets/text_store
common="--overwrite --dataset humanml --diffusion_steps 50 --num_steps 200 --save_interval 200 --log_interval 10 --train_platform_type TensorboardPlatform"
export DIFFUSION_TRAINING_TEST=1   # MDM's own hook: return after the first checkpoint past step 0

mkdir -p $out
run() {  # name, command...; skipped if its checkpoint is already there
    local name=$1; shift
    [ -f $out/$name/model000000200.pt ] || "$@" --save_dir $out/$name $common > $out/$name.log 2>&1
}
stock="$py $root/scripts/fixed_attention.py -m train.train_mdm"
ours="$py $root/experiments/baseline/train_instrumented.py"
run stock_a   $stock
run stock_b   $stock
run clipstore $ours --use_ema --text_store $store/clip-vitb32-mdm
run qwen      $ours --use_ema --text_store $store/qwen3-emb-4b/pca512

$py - "$root" <<'PY'
import json, re, sys, time, torch
root, out = sys.argv[1], 'save/_eq_e005'
def weights(name):
    sd = torch.load(f'{out}/{name}/model000000200.pt', map_location='cpu')
    sd = sd['model'] if 'model' in sd else sd
    return {k: v for k, v in sd.items() if k != 'text_store_sha'}
def losses(name):
    return [float(x) for x in re.findall(r'step\[\d+\]: loss\[([\d.]+)\]', open(f'{out}/{name}.log').read())]
ref, ref_l = weights('stock_a'), losses('stock_a')
print(f'{len(ref)} tensors, {len(ref_l)} logged losses; stock_a: {ref_l[:3]} ... {ref_l[-3:]}')
diff = {}
for name in ['stock_b', 'clipstore', 'qwen']:
    w, l = weights(name), losses(name)
    assert w.keys() == ref.keys(), name
    diff[name] = (max((w[k].float() - ref[k].float()).abs().max().item() for k in ref),
                  max(abs(a - b) for a, b in zip(l, ref_l)))
    print(f'{name:10s} vs stock_a: max |weight diff| = {diff[name][0]:.3e}, max |loss diff| = {diff[name][1]:.3e}')
fw, fl = diff['stock_b']
ok = diff['clipstore'][0] <= 3 * max(fw, 1e-6) and diff['clipstore'][1] <= max(3 * fl, 5e-5)
print('RESULT:', 'PASS, CLIP-store path trains like stock MDM' if ok else 'FAIL')
g = f'{root}/mdm_assets/text_store/gates.json'
gates = json.load(open(g))
gates['equivalence.G4_clipstore_vs_stock'] = dict(passed=ok, at=time.strftime('%Y-%m-%d %H:%M:%S'), detail=
    f"clipstore {diff['clipstore'][0]:.2e} / loss {diff['clipstore'][1]:.1e}; stock_b {fw:.2e} / {fl:.1e}; qwen {diff['qwen'][0]:.2e} / {diff['qwen'][1]:.1e}")
json.dump(gates, open(g, 'w'), indent=1)
sys.exit(0 if ok else 1)
PY
