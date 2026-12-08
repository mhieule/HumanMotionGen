"""Prompt checks over training, E005 (Qwen) vs E003 (CLIP), 25k-200k. Run from the repo root:
    baselines/mdm/.venv/bin/python experiments/text_encoder/compare_checks.py
Same 18 prompts, seeds 0-9, EMA weights, CFG 2.5 and the same starting noise per seed in both runs
(experiments/visualize/sample_checkpoints.py), scored with the joint checks of experiments/visualize/checks.py.
Writes experiments/text_encoder/plots/checks_compare.png and a copy in vault/99 Attachments/meeting05/.
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/visualize'))
from checks import CHECKS, run_check  # noqa: E402

RUNS = {'E003  CLIP': ('E003_mdm50_baseline', '#2a78d6'), 'E005  Qwen3-Emb-4B': ('E005_qwen4b_text', '#d6532a')}
MAX_STEP = 200_000
NOTES = {'jjack': 'note: E005 hops lower (10.5 vs 13.4 cm; GT 19.5 cm),\nunder the 12 cm jump threshold; arms/legs as E003'}


def load(run):
    d = np.load(ROOT / f'mdm_assets/save/{run}/vis_all/samples.npz')
    sc = json.loads((ROOT / f'mdm_assets/save/{run}/vis_all/scores.json').read_text())
    steps = [int(s) for s in d['steps'] if int(s) <= MAX_STEP]
    seeds = [int(s) for s in d['seeds']]
    keys = list(d['keys'])
    passed = {k: np.array([[run_check(k, d[f'{s}/{sd}/{k}']) for sd in seeds] for s in steps], float)
              for k in keys if k in CHECKS}
    tmr = np.array([[[sc['samples'][f'{s}/{sd}/{k}']['tmr'] for sd in seeds] for s in steps] for k in keys])
    return dict(steps=np.array(steps), passed=passed, tmr=tmr, texts=dict(zip(keys, d['texts'])), n=len(seeds))


def main():
    data = {name: load(run) for name, (run, _) in RUNS.items()}
    first = next(iter(data.values()))
    checked = list(first['passed'])
    fig, axes = plt.subplots(4, 4, figsize=(17, 13.5))
    axes = axes.ravel()
    panels = [('pooled', f'All {len(checked)} checks pooled: pass rate'), ('tmr', 'All 18 prompts: mean TMR sim')] + \
             [(k, first['texts'][k]) for k in checked]
    for ax, (key, title) in zip(axes, panels):
        for name, (_, color) in RUNS.items():
            r = data[name]
            x = r['steps'] / 1000
            if key == 'pooled':
                y = np.mean([r['passed'][k] for k in checked], axis=(0, 2))
            elif key == 'tmr':
                y = r['tmr'].mean(axis=(0, 2))
            else:
                y = r['passed'][key].mean(1)
            ax.plot(x, y, '-o', ms=3.5, lw=1.8, color=color, label=name)
        cut = lambda t, n: t if len(t) <= n else t[:n - 1] + '…'
        bold = key in ('pooled', 'tmr')
        ax.set_title(cut(title, 46) + ('' if bold else '\ncheck: ' + cut(CHECKS[key][0], 46)) +
                     (f'\n{NOTES[key]}' if key in NOTES else ''), fontsize=8.5, loc='left',
                     fontweight='bold' if bold else 'normal')
        if key != 'tmr':
            ax.set_ylim(-0.04, 1.04)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlim(15, 210)
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes[len(panels):]:
        ax.axis('off')
    axes[0].legend(frameon=False, fontsize=9, loc='lower right')
    for ax in axes[-4:]:
        ax.set_xlabel('training step (k)')
    fig.suptitle('Prompt checks over training: E005 (Qwen text vector) vs E003 (CLIP)\n'
                 f'EMA weights, CFG 2.5, {first["n"]} seeds per prompt and checkpoint, same starting noise in both runs. '
                 'Pass = the measurable part of the prompt happened (joint measurement, no visual judgment).',
                 fontsize=9.5, x=0.01, ha='left', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = ROOT / 'experiments/text_encoder/plots/checks_compare.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    vault = ROOT / 'vault/99 Attachments/meeting05/e005_checks_vs_e003.png'
    shutil.copy(out, vault)
    print(f'wrote {out} and {vault}')
    # numbers for the note: all 8 checkpoints (25k-200k) pooled per check, and the 175k-200k window
    for label, sel in [('25k-200k', slice(None)), ('175k-200k', slice(-2, None))]:
        print(f'\n{label}: check  E003  E005')
        for k in checked + ['pooled']:
            v = [np.mean([r['passed'][c][sel] for c in checked]) if k == 'pooled' else r['passed'][k][sel].mean()
                 for r in data.values()]
            print(f'  {k:10s} {v[0]:5.0%} {v[1]:5.0%}')


if __name__ == '__main__':
    main()
