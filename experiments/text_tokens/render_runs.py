"""Side-by-side videos of E003 / E005 / E005b on the same prompt, same noise (one checkpoint).

    baselines/mdm/.venv/bin/python experiments/text_tokens/render_runs.py --set order --keys wave_walk right_left
    baselines/mdm/.venv/bin/python experiments/text_tokens/render_runs.py --set vis_all --keys kickpunch

One MP4 per prompt: rows = seeds, columns = runs. Each panel title says whether the sample passes the
prompt's automatic check (green ✓ / red ✗): order checks (order_checks.py) for --set order, the
18-prompt checks (experiments/visualize/checks.py) for --set vis_all.
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'experiments/visualize')]
from render_grid import render  # noqa: E402

SAVE = ROOT / 'mdm_assets/save'
RUNS = {'E003': SAVE / 'E003_mdm50_baseline', 'E005': SAVE / 'E005_qwen4b_text', 'E005b': SAVE / 'E005b_qwen4b_tokens'}
NAMES = {'E003': 'E003 CLIP', 'E005': 'E005 Qwen vec', 'E005b': 'E005b Qwen tokens'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=['order', 'vis_all'], default='order')
    ap.add_argument('--keys', nargs='+', required=True)
    ap.add_argument('--step', type=int, default=200000)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3])
    ap.add_argument('--out', type=Path, default=ROOT / 'vault/99 Attachments/meeting06')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.set == 'order':
        from order_checks import run_order_check as check
        sub = 'vis_order'
    else:
        from checks import run_check as check
        sub = 'vis_all'
    data = {r: np.load(p / sub / 'samples.npz') for r, p in RUNS.items()}
    keys = list(data['E005b']['keys'])
    texts = list(data['E005b']['texts'])
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for key in a.keys:
        rows = []
        for seed in a.seeds:
            row = []
            for r, d in data.items():
                j = d[f'{a.step}/{seed}/{key}']
                try:
                    ok = check(key, j)
                except KeyError:
                    ok = None
                mark = '' if ok is None else (' ✓' if ok else ' ✗')
                color = '#333333' if ok is None else ('#2ca02c' if ok else '#d62728')
                row.append((j, f'{NAMES[r]} · s{seed}{mark}', color))
            rows.append(row)
        n = max(len(c[0]) for row in rows for c in row)
        jobs.append((str(a.out / f'runs_{key}.mp4'), texts[keys.index(key)] + f'  ({a.step // 1000}k)', rows, n))
    with Pool(min(a.workers, len(jobs))) as p:
        for path in p.imap_unordered(render, jobs):
            print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
