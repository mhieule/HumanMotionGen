"""Qualitative checks over training: pass rate of each prompt check and TMR sim per checkpoint.

    baselines/mdm/.venv/bin/python experiments/visualize/analyze_checks.py \
        --dir mdm_assets/save/E003_mdm50_baseline/vis_all --plot <png> --json <summary json>

Compares a window around the proxy length (default 175k-225k) with the end of the run
(default 675k-750k) per check: pass rates, difference with a 95% bootstrap CI (resampling
samples within each window). Prints a markdown table.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checks import CHECKS, run_check  # noqa: E402

BLUE, INK, MUTED, GRID, SURFACE = '#2a78d6', '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def boot_diff(a, b, n=4000, rng=np.random.default_rng(0)):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', type=Path, required=True)
    ap.add_argument('--proxy', type=int, nargs=2, default=[175000, 225000])
    ap.add_argument('--final', type=int, nargs=2, default=[675000, 750000])
    ap.add_argument('--plot', type=Path)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    d = np.load(a.dir / 'samples.npz')
    sc = json.loads((a.dir / 'scores.json').read_text())
    keys, texts = list(d['keys']), list(d['texts'])
    steps, seeds = [int(s) for s in d['steps']], [int(s) for s in d['seeds']]
    checked = [k for k in keys if k in CHECKS]

    gt = {k: run_check(k, d[f'gt/{k}']) for k in checked if f'gt/{k}' in d.files}
    assert all(gt.values()), f'a check fails on its own ground truth: {gt}'
    passed = {k: np.array([[run_check(k, d[f'{s}/{sd}/{k}']) for sd in seeds] for s in steps], float)
              for k in checked}                                     # [steps, seeds]
    tmr = {k: np.array([[sc['samples'][f'{s}/{sd}/{k}']['tmr'] for sd in seeds] for s in steps])
           for k in keys}
    pooled = np.stack([passed[k] for k in checked], 0)              # [checks, steps, seeds]
    tmr_all = np.stack([tmr[k] for k in keys], 0)

    win = lambda lo, hi: [i for i, s in enumerate(steps) if lo <= s <= hi]
    P, F = win(*a.proxy), win(*a.final)
    rows = []
    for k in checked + ['ALL']:
        x = pooled.reshape(-1, len(steps), len(seeds)) if k == 'ALL' else passed[k][None]
        p, f = x[:, P].ravel(), x[:, F].ravel()
        diff, lo, hi = boot_diff(p, f)
        rows.append(dict(key=k, check='all checks pooled' if k == 'ALL' else CHECKS[k][0],
                         proxy=p.mean(), final=f.mean(), diff=diff, lo=lo, hi=hi, n_proxy=len(p), n_final=len(f)))
    for k in keys + ['ALL']:
        x = tmr_all if k == 'ALL' else tmr[k][None]
        diff, lo, hi = boot_diff(x[:, P].ravel(), x[:, F].ravel())
        next((r for r in rows if r['key'] == k), None) or rows.append(dict(key=k, check='(no check)'))
        r = next(r for r in rows if r['key'] == k)
        r.update(tmr_proxy=x[:, P].mean(), tmr_final=x[:, F].mean(), tmr_diff=diff, tmr_lo=lo, tmr_hi=hi)

    lab = lambda lo, hi: f'{lo // 1000}–{hi // 1000}k'
    print(f'| Prompt | Check | Pass {lab(*a.proxy)} | Pass {lab(*a.final)} | Δ [95% CI] | TMR {lab(*a.proxy)} | TMR {lab(*a.final)} | Δ TMR [95% CI] |')
    print('|---|---|---|---|---|---|---|---|')
    order = checked + [k for k in keys if k not in CHECKS] + ['ALL']
    for k in order:
        r = next(r for r in rows if r['key'] == k)
        name = 'all prompts' if k == 'ALL' else texts[keys.index(k)]
        name = name if len(name) <= 50 else name[:49] + '…'
        sig = lambda lo, hi: ' ✱' if hi < 0 or lo > 0 else ''
        pc = (f"{r['proxy']:.0%} | {r['final']:.0%} | {r['diff']:+.0%} [{r['lo']:+.0%}, {r['hi']:+.0%}]{sig(r['lo'], r['hi'])}"
              if 'proxy' in r else '— | — | —')
        print(f"| {name} | {r['check']} | {pc} | {r['tmr_proxy']:.2f} | {r['tmr_final']:.2f} | "
              f"{r['tmr_diff']:+.2f} [{r['tmr_lo']:+.2f}, {r['tmr_hi']:+.2f}]{sig(r['tmr_lo'], r['tmr_hi'])} |")

    curve = {'steps': steps, 'pass_all': pooled.mean((0, 2)).tolist(), 'tmr_all': tmr_all.mean((0, 2)).tolist(),
             'pass': {k: passed[k].mean(1).tolist() for k in checked}, 'tmr': {k: tmr[k].mean(1).tolist() for k in keys},
             'rows': rows}
    print('\nstep   pass(all)  TMR(all)')
    for s, p_, t in zip(steps, curve['pass_all'], curve['tmr_all']):
        print(f'{s // 1000:>4}k   {p_:.2f}       {t:.3f}')
    if a.json:
        a.json.write_text(json.dumps(curve, indent=1, default=float))
    if a.plot:
        plot(a.plot, steps, passed, pooled, tmr_all, checked, texts, keys, a.proxy, a.final, len(seeds))


def style(ax, ylim=(0, 1.02)):
    ax.set_facecolor(SURFACE)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_ylim(*ylim)
    ax.set_xlim(0, 760)


def plot(path, steps, passed, pooled, tmr_all, checked, texts, keys, proxy, final, n_seeds):
    x = np.array(steps) / 1000
    smooth = lambda y: np.convolve(np.pad(y, 1, mode='edge'), np.ones(3) / 3, mode='valid')
    n = len(checked) + 2
    nc = 4
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.3 * nr), dpi=110, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    axs = axs.ravel()
    panels = [(f'All {len(checked)} checks pooled — pass rate', pooled.mean((0, 2)), 'rate', len(checked) * n_seeds),
              ('All 18 prompts — mean TMR sim', tmr_all.mean((0, 2)), 'tmr', None)] + \
             [(texts[keys.index(k)], passed[k].mean(1), 'rate', n_seeds) for k in checked]
    for ax, (title, y, kind, n_s) in zip(axs, panels):
        style(ax, (0, 1.02) if kind == 'rate' else (0.2, 0.8))
        ax.axvspan(proxy[0] / 1000, proxy[1] / 1000, color='#f0efec', lw=0)
        ax.axvline(200, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.plot(x, smooth(y), color=BLUE, lw=2, solid_capstyle='round')
        ax.plot(x, y, 'o', color=BLUE, ms=3, alpha=0.45, mec='none')
        t = title if len(title) <= 44 else title[:43] + '…'
        ax.set_title(t, fontsize=8.5, color=INK, loc='left', fontweight='bold' if kind == 'tmr' or 'pooled' in title else 'normal')
        if kind == 'rate':
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for ax in axs[len(panels):]:
        ax.set_visible(False)
    for ax in axs[-nc:]:
        ax.set_xlabel('training steps (k)', fontsize=8, color=MUTED)
    fig.suptitle(f'E003 qualitative checks over training (EMA, CFG 2.5, {n_seeds} samples per prompt and checkpoint; '
                 f'dots = checkpoints, line = 3-checkpoint mean, dashed = 200k)', fontsize=9.5, color=INK, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, facecolor=SURFACE)
    print('wrote', path)


if __name__ == '__main__':
    main()
