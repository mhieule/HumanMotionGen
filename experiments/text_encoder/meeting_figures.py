"""Figures for the Meeting 05 note (re-run any time to refresh with the newest evaluations):
    baselines/mdm/.venv/bin/python experiments/text_encoder/meeting_figures.py
Writes to vault/99 Attachments/meeting05/:
    probe_triples.png   training-free probe: CLIP (as MDM uses it) vs Qwen3-Embedding 0.6B / 4B
    e005_vs_e003.png    E005 (Qwen) vs E003 (CLIP) benchmark curves, val split, EMA, CFG 2.5
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'vault/99 Attachments/meeting05'
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import METRICS, SAVE, bench, steps_of  # noqa: E402

CLIP, QWEN, QWEN_S, INK, MUTED, GRID = '#2a78d6', '#d6532a', '#f0a37f', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})


def probe_table():
    """Rows of section 1 (triples) and the probe R@1 row of section 2 from experiments/text_probe/RESULTS.md."""
    md = (ROOT / 'experiments/text_probe/RESULTS.md').read_text()
    lines = [l for l in md.splitlines() if l.startswith('|')]
    header = [c.strip() for c in lines[0].strip('|').split('|')]
    cols = {'CLIP ViT-B/32, as MDM (20 tokens)': 'CLIP (as in MDM)', 'Qwen3-Embedding-0.6B': 'Qwen3-Emb 0.6B',
            'Qwen3-Embedding-4B': 'Qwen3-Emb 4B'}
    idx = {cols[h]: i for i, h in enumerate(header) if h in cols}
    cats, r1 = {}, {}
    for l in lines:
        cells = [c.strip().replace('**', '') for c in l.strip('|').split('|')]
        name = cells[0].replace('*', '')
        m = re.match(r'(left/right|counting|order|direction|speed|all except control)', name)
        if m and '%' in cells[1] and '·' in cells[1] and m.group(1) not in cats:
            cats[m.group(1)] = {k: int(cells[i].split('%')[0]) for k, i in idx.items()}
        if name.startswith('probe R@1'):
            r1 = {k: float(cells[i]) for k, i in idx.items()}
    return cats, r1


def fig_probe():
    cats, r1 = probe_table()
    order = ['left/right', 'counting', 'direction', 'speed', 'order', 'all except control']
    enc = ['CLIP (as in MDM)', 'Qwen3-Emb 0.6B', 'Qwen3-Emb 4B']
    colors = [CLIP, QWEN_S, QWEN]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={'width_ratios': [3.2, 1]})
    x, w = np.arange(len(order)), 0.26
    for i, (e, c) in enumerate(zip(enc, colors)):
        v = [cats[k][e] for k in order]
        bars = ax.bar(x + (i - 1) * w, v, w, color=c, label=e)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f'{val}', ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xticks(x, ['left/right', 'counting', 'direction', 'speed', 'order\n(sequence)', 'ALL'])
    ax.axvspan(len(order) - 1.5, len(order) - 0.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.set_ylim(0, 132)
    ax.set_ylabel('caption pairs separated (%)')
    ax.set_title('Does the text vector tell "right leg" from "left leg"? (56 minimal pairs)', fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9, ncol=3, loc='upper left')
    v = [r1[e] for e in enc]
    bars = ax2.bar(range(3), v, 0.6, color=colors)
    for b, val in zip(bars, v):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.01, f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    ax2.set_xticks(range(3), ['CLIP', '0.6B', '4B'])
    ax2.set_ylim(0, 0.85)
    ax2.set_title('Linear probe text→motion\nretrieval R@1 (test)', fontsize=10, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'probe_triples.png', dpi=150)
    plt.close(fig)


def fig_e005():
    A, B = SAVE / 'E003_mdm50_baseline', SAVE / 'E005_qwen4b_text'
    panels = [('fid', 'FID ↓', (0.4, 3.0)), ('r3', 'R-precision top-3 ↑', (0.55, 0.84)), ('mm', 'MM-Dist ↓', (2.8, 4.6)),
              ('tmr', 'TMR text–motion sim ↑', (0.2, 0.54))]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    sb = steps_of(B)
    for ax, (key, title, ylim) in zip(axes, panels):
        val = lambda run, s: np.mean(METRICS[key][1](bench(run, 'val', 'ema', 'cfg2.5', s)))
        xa = [s for s in steps_of(A) if s <= 200_000]
        ax.plot(np.array(xa) / 1e3, [val(A, s) for s in xa], '-o', ms=2.5, lw=1.6, color=CLIP, label='E003  CLIP')
        ax.plot(np.array(sb) / 1e3, [val(B, s) for s in sb], '-o', ms=2.5, lw=1.6, color=QWEN, label='E005  Qwen3-Emb-4B')
        for s, ls, lab in [(200_000, '--', 'E003 at 200k (proxy end)'), (750_000, ':', 'E003 at 750k (fully trained)')]:
            if bench(A, 'val', 'ema', 'cfg2.5', s):
                ax.axhline(val(A, s), color=CLIP, ls=ls, lw=1.1, alpha=0.9, label=lab)
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_xlabel('training step (k)')
        ax.set_xlim(20, 205)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.35, color=GRID)
    axes[0].legend(frameon=False, fontsize=8, loc='upper right')
    fig.suptitle(f'Val split, EMA weights, CFG 2.5, 1000 motions × 3 reps, from 20k on · E005 evaluated up to {sb[-1] // 1000}k',
                 fontsize=9, color=MUTED, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(OUT / 'e005_vs_e003.png', dpi=150)
    plt.close(fig)
    return sb[-1]


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    fig_probe()
    last = fig_e005()
    print(f'wrote {OUT}/probe_triples.png and e005_vs_e003.png (E005 up to {last // 1000}k)')
