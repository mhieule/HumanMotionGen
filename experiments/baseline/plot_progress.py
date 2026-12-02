"""Benchmark metrics over training on a LINEAR step axis (companion to analyze.py's log-scale plot).

    cd baselines/mdm && .venv/bin/python ../../experiments/baseline/plot_progress.py --run save/E003_mdm50_baseline

Default sampler only (CFG 2.5, val). Raw weights: each checkpoint as a dot plus the mean of 3
neighbouring checkpoints as the trend line (single raw checkpoints are noisy). EMA weights: line
with 95% CI band. Ticks show steps and pure training hours (steps / measured uncontended speed).
Writes experiments/baseline/plots/progress_linear.png.
"""
import argparse
import os
import statistics as st
from pathlib import Path

import numpy as np

from analyze import COLOR, GRID, INK, MUTED, load_eval, load_run, reference  # same data + palette as RESULTS.md

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PANELS = [('fid', 'FID', 'lower is better', True), ('r3', 'R-precision top-3', 'higher is better', False),
          ('matching', 'MM-Dist', 'lower is better', False), ('diversity', 'Diversity', 'closer to real is better', False)]
YLIM = {'r3': (0.55, 0.82), 'matching': (2.85, 4.0), 'diversity': (9.3, 10.8)}  # early, far-off checkpoints clipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='save/E003_mdm50_baseline')
    ap.add_argument('--mark', type=int, default=200_000, help='vertical marker (raw: 90%% of the gain held from here)')
    a = ap.parse_args()
    run = Path(a.run)
    ev, _, log = load_run(run)
    ref, real = reference(run)
    speed = st.median(r['steps_per_sec'] for r in log if r.get('steps_per_sec') and not r.get('eval_running'))
    last = log[-1]['step']

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), sharex=True)
    for ax, (key, title, hint, logy) in zip(axes.flat, PANELS):
        ax.set_title(f'{title}  ({hint})', loc='left', fontsize=10, color=INK, pad=6)
        for w in ['raw', 'ema']:
            d = ev.get(('val', w, 'cfg2.5'), {})
            steps = np.array(sorted(d))
            y = np.array([d[s][key][0] for s in steps])
            if w == 'raw':
                ax.plot(steps, y, 'o', color=COLOR[w], markersize=3.5, alpha=0.45, linewidth=0)
                trend = np.array([y[max(0, i - 1): i + 2].mean() for i in range(len(y))])
                ax.plot(steps, trend, color=COLOR[w], linewidth=2, label='raw weights (dots: checkpoints; line: mean of 3 neighbours)')
            else:
                ci = np.array([d[s][key][1] for s in steps])
                ax.fill_between(steps, y - ci, y + ci, color=COLOR[w], alpha=0.15, linewidth=0)
                ax.plot(steps, y, color=COLOR[w], linewidth=2, marker='o', markersize=3, label='EMA weights (band: 95% CI)')
        if key in ref:
            ax.axhline(ref[key], color=MUTED, linewidth=1.2, linestyle='--', label='released checkpoint (750k)')
        if real.get(key) is not None:
            ax.axhline(real[key], color=MUTED, linewidth=1.2, linestyle=':', label='real motions')
        ax.axvline(a.mark, color=GRID, linewidth=1.5, zorder=0)
        if logy:
            ax.set_yscale('log')
            ax.set_ylim(0.3, 10)
            ax.set_yticks([0.3, 0.5, 0.7, 1, 2, 3, 5, 10])
            ax.set_yticklabels(['0.3', '0.5', '0.7', '1', '2', '3', '5', '10'])
            ax.minorticks_off()
            ax.text(a.mark + 8000, 7, f'{a.mark // 1000}k: raw holds 90% of its\nfinal gain on FID, R@3, MM-Dist',
                    fontsize=8, color=MUTED, va='top')
        else:
            ax.set_ylim(*YLIM[key])
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ticks = list(range(0, 700_001, 100_000))
    for ax in axes[1]:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f'{t // 1000}k\n{t / speed / 3600:.0f} h' for t in ticks])
        ax.set_xlabel(f'training steps / pure training time at {speed:.2f} steps/s', fontsize=8, color=MUTED)
    axes[0][0].set_xlim(0, 760_000)
    handles = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.suptitle(f'E003: val metrics over training (default sampler, CFG 2.5) · step {last:,} of 750,000',
                 x=0.01, y=0.985, ha='left', fontsize=11, color=INK)
    fig.legend(handles.values(), handles.keys(), loc='upper left', ncol=4, fontsize=9, frameon=False, labelcolor=MUTED,
               bbox_to_anchor=(0.005, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = HERE / 'plots' / 'progress_linear.png'
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == '__main__':
    main()
