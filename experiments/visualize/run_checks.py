"""Deterministic prompt checks for ONE checkpoint: the cheap, frequent evaluation (Meeting 06, section 1b).

Run from baselines/mdm with its venv:
    .venv/bin/python ../../experiments/visualize/run_checks.py --run save/E005c_... --step 50000

Samples the 18-prompt set (experiments/visualize/prompts.json) and the 12 order prompts
(experiments/text_tokens/order_prompts.json), seeds 0-9, EMA weights, CFG 2.5, with
sample_checkpoints.py, which seeds every (prompt set, seed) the same way at every checkpoint and in
every run, so results are paired across checkpoints and runs. Then applies the joint checks
(checks.py, order_checks.py) and writes <run>/checks/s<step>.json:
    {"step", "complete": true, "seconds", "prompts": {key: {"pass": [10 x bool|null], "tmr": [10 x float]}},
     "order": {...}, "pooled": {"prompts": pass rate, "order": pass rate}, "tmr_mean": {...}}
Samples stay in <run>/checks/s<step>/{prompts,order}/ (samples.npz, scores.json).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'experiments/visualize'), str(ROOT / 'experiments/text_tokens')]
from checks import run_check  # noqa: E402
from order_checks import run_order_check  # noqa: E402

SETS = {'prompts': (ROOT / 'experiments/visualize/prompts.json', run_check),
        'order': (ROOT / 'experiments/text_tokens/order_prompts.json', run_order_check)}
SEEDS = list(range(10))


def evaluate(d, check):
    A = np.load(d / 'samples.npz')
    sc = json.loads((d / 'scores.json').read_text())['samples']
    step = int(A['steps'][0])
    out = {}
    for k in A['keys']:
        k = str(k)
        out[k] = dict(
            passed=[check(k, A[f'{step}/{s}/{k}']) for s in SEEDS],
            tmr=[sc[f'{step}/{s}/{k}']['tmr'] for s in SEEDS])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--step', type=int, required=True)
    a = ap.parse_args()
    t0 = time.time()
    base = a.run / 'checks' / f's{a.step:09d}'
    res = dict(step=a.step, seeds=SEEDS, weights='ema', scale=2.5)
    for name, (prompts, check) in SETS.items():
        d = base / name
        if not (d / 'scores.json').exists():
            subprocess.run([sys.executable, str(ROOT / 'experiments/visualize/sample_checkpoints.py'),
                            '--run', str(a.run), '--steps', str(a.step), '--seeds', *map(str, SEEDS),
                            '--weights', 'ema', '--scale', '2.5', '--prompts', str(prompts), '--out', str(d)],
                           check=True)
        res[name] = evaluate(d, check)
    res['pooled'] = {n: float(np.mean([p for v in res[n].values() for p in v['passed'] if p is not None]))
                     for n in SETS}
    res['tmr_mean'] = {n: float(np.mean([t for v in res[n].values() for t in v['tmr']])) for n in SETS}
    res['seconds'] = round(time.time() - t0, 1)
    res['complete'] = True
    out = a.run / 'checks' / f's{a.step:09d}.json'
    out.write_text(json.dumps(res, indent=1))
    print(f'step {a.step}: prompt checks {res["pooled"]["prompts"]:.0%}, order {res["pooled"]["order"]:.0%}, '
          f'TMR {res["tmr_mean"]["prompts"]:.3f} / {res["tmr_mean"]["order"]:.3f} ({res["seconds"]} s) -> {out}')


if __name__ == '__main__':
    main()
