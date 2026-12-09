"""Figures for the Meeting 06 note (re-run any time):
    baselines/mdm/.venv/bin/python experiments/text_tokens/meeting_figures.py
Writes to vault/99 Attachments/meeting06/:
    e005b_vs_e005.png   benchmark curves E003 / E005 / E005b (copy of plots/compare.png)
    order_checks.png    pass rate per order prompt, E003 / E005 / E005b (175k + 200k, seeds 0-9, same noise)
Videos: render_runs.py.
"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'vault/99 Attachments/meeting06'
sys.path.insert(0, str(HERE))
from compare import order_checks  # noqa: E402

COL = {'E003': '#2a78d6', 'E005': '#d6532a', 'E005b': '#2ca02c'}
LBL = {'E003': 'E003 CLIP vector', 'E005': 'E005 Qwen vector', 'E005b': 'E005b Qwen vector + tokens'}
SHORT = {'walk_sit': 'walk → sit ✓cal', 'sit_walk': 'sit → stand+walk', 'jump_walk': 'jump → walk ✓cal',
         'walk_jump': 'walk → jump', 'walk_run': 'walk → run', 'run_walk': 'run → walk',
         'larm_rarm': 'L arm → R arm', 'rarm_larm': 'R arm → L arm', 'wave_walk': 'wave → walk',
         'walk_wave': 'walk → wave', 'left_right': 'turn L → turn R', 'right_left': 'turn R → turn L'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / 'plots/compare.png', OUT / 'e005b_vs_e005.png')
    oc = order_checks()
    rows = oc['rows']
    names = [SHORT.get(r['key'], r['key']) for r in rows] + ['all 12 pooled']
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 3.6))
    for i, run in enumerate(['E003', 'E005', 'E005b']):
        v = [100 * np.mean(r[run]) for r in rows] + [100 * np.mean(oc['pooled'][run])]
        ax.bar(x + (i - 1) * 0.27, v, 0.27, color=COL[run], label=LBL[run])
    ax.axvline(len(rows) - 0.5, color='#999999', lw=0.8, ls='--')
    ax.set_xticks(x, names, rotation=25, ha='right', fontsize=9)
    ax.set_ylabel('pass rate (%)')
    ax.set_ylim(0, 105)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e4e3df')
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.15))
    ax.set_title('Order prompts: 20 samples per run (175k + 200k × seeds 0–9, same noise); ✓cal = check validated on real motions',
                 fontsize=9, pad=28)
    fig.tight_layout()
    fig.savefig(OUT / 'order_checks.png', dpi=140)
    print('wrote', OUT / 'order_checks.png')


if __name__ == '__main__':
    main()
