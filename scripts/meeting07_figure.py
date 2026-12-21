"""Meeting 07 figure: E005b ... E007 side by side (val window 170k-200k, EMA, CFG 2.5; checks = pooled pass rate
over the 170k-200k checkpoints, same seeds and noise in every run).
Numbers are copied from the runs' reports:
  experiments/text_tokens/RESULTS.md (E005b), experiments/text_proj/RESULTS.md (E005c),
  experiments/text_xattn/RESULTS.md (E005d), experiments/noise_scale/RESULTS.md (E006),
  experiments/noise_scale/RESULTS_E006c.md (E006c), experiments/xyz_rep/RESULTS.md (E007, scored after IK).
    python3 scripts/meeting07_figure.py   ->  vault/99 Attachments/meeting07/runs_compared.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'vault/99 Attachments/meeting07/runs_compared.png'
RUNS = ['E005b\ntokens in seq.', 'E005c\nlearned proj.', 'E005d\ncross-attn', 'E006\ns = 5', 'E006c\ns = 2.5', 'E007\nXYZ, s = 5']
#        metric, values per run, lower is better, axis cap (values above are drawn at the cap with an arrow)
PANELS = [
    ('FID ↓', [0.374, 0.368, 0.309, 0.253, 0.227, 0.665], True, None, '{:.3f}'),
    ('R@3 ↑', [0.836, 0.836, 0.845, 0.826, 0.832, 0.771], False, None, '{:.3f}'),
    ('TMR sim ↑', [0.547, 0.550, 0.558, 0.574, 0.572, 0.487], False, None, '{:.3f}'),
    ('Foot slide cm/s ↓', [7.28, 7.22, 7.15, 8.12, 7.50, 15.80], True, 9.5, '{:.2f}'),
    ('Order checks % ↑', [61, 57, 75, 83, 74, 65], False, None, '{:.0f}'),
    ('18-prompt checks % ↑', [71, 71, 70, 78, 74, 82], False, None, '{:.0f}'),
]
GREY, BLUE, ORANGE, INK, MUTE = '#b8bcc4', '#257de0', '#f47230', '#10131a', '#5b6170'
COL = [GREY, GREY, BLUE, GREY, ORANGE, GREY]   # E005d = current default, E006c = base for E006b

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#cfd3da', 'xtick.color': MUTE, 'ytick.color': INK})
fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), dpi=130)
y = list(range(len(RUNS)))[::-1]
for ax, (title, vals, low, cap, fmt) in zip(axes.flat, PANELS):
    lo = min(vals) * (0.8 if low else 0.95)
    hi = cap if cap else max(vals) * (1.08 if low else 1.03)
    if not low:
        lo = min(vals) - (max(vals) - min(vals)) * 0.6
    drawn = [min(v, cap) if cap else v for v in vals]
    ax.barh(y, [d - lo for d in drawn], left=lo, color=COL, height=0.62)
    ax.axvline(vals[2], color=BLUE, lw=1, ls='--', zorder=0)
    for yi, v, d in zip(y, vals, drawn):
        over = cap and v > cap
        ax.text(d + (hi - lo) * 0.015, yi, fmt.format(v) + (' ▸' if over else ''), va='center', fontsize=9, color=INK,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    ax.set_xlim(lo, hi + (hi - lo) * 0.22)
    ax.set_yticks(y)
    ax.set_yticklabels(RUNS if ax in axes[:, 0] else [''] * len(RUNS), fontsize=9)
    ax.set_title(title, loc='left', fontweight='bold', fontsize=11, color=INK)
    ax.tick_params(axis='y', length=0)
fig.suptitle('E005b–E007, val window 170k–200k (EMA, CFG 2.5).  Blue = default (E005d, dashed line); '
             'orange = base for E006b', x=0.01, ha='left', fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print('saved', OUT)
