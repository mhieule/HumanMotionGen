"""Diagram: where E005's sentence vector and E005b's per-word features come from in Qwen3-Embedding-4B.
    baselines/mdm/.venv/bin/python experiments/text_tokens/qwen_tokens_figure.py
Writes vault/99 Attachments/meeting06/qwen_token_features.png. Tokens are the real Qwen tokenization of the caption.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'vault/99 Attachments/meeting06/qwen_token_features.png'
TOKENS = ['a', ' person', ' walks', ' forward', ',', ' then', ' sits', ' down', '.', '<|endoftext|>']
ROWS = [('layer 0  (word embeddings)', 0), ('layer 1', 1), ('layer 2', 2), ('⋮', None), ('layer 35', 35),
        ('layer 36  (last)', 36)]
INK, MUTED, CELL, EDGE = '#191919', '#666666', '#efefef', '#c9c9c9'
BLUE, ORANGE = '#257de0', '#f47230'

W, H, GX, GY = 1.0, 0.62, 0.22, 0.30            # cell size and gaps
n = len(TOKENS)
fig, ax = plt.subplots(figsize=(15, 7.4))
ax.set_xlim(-3.2, n * (W + GX) + 5.6)
ax.set_ylim(-1.6, len(ROWS) * (H + GY) + 2.6)
ax.set_aspect('equal')
ax.axis('off')


def xy(col, row):
    return col * (W + GX), row * (H + GY) + (1.1 if row >= 5 else 0)   # extra gap below the last layer


for r, (label, layer) in enumerate(ROWS):
    y = xy(0, r)[1]
    ax.text(-0.25, y + H / 2, label, ha='right', va='center', fontsize=10.5, color=INK if layer == 36 else MUTED,
            fontweight='bold' if layer == 36 else 'normal')
    if layer is None:
        for c in range(n):
            ax.text(xy(c, r)[0] + W / 2, y + H / 2, '⋮', ha='center', va='center', fontsize=14, color=MUTED)
        continue
    for c in range(n):
        x = xy(c, r)[0]
        face, edge, lw = CELL, EDGE, 1.0
        if layer == 36:
            face, edge, lw = ('#fde3d5', ORANGE, 2.4) if c == n - 1 else ('#d7e7f9', BLUE, 2.0)
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0,rounding_size=0.08',
                                    fc=face, ec=edge, lw=lw))
        if r == 0 and c == 0:
            ax.text(x + W / 2, y + H / 2, '2560', ha='center', va='center', fontsize=8.5, color=MUTED)

# token labels under the grid
for c, t in enumerate(TOKENS):
    x = xy(c, 0)[0] + W / 2
    ax.text(x, -0.25, repr(t.replace('<|endoftext|>', 'EOT'))[1:-1] if t != '<|endoftext|>' else '<|endoftext|>',
            ha='center', va='top', fontsize=10.5 if c < n - 1 else 9, color=INK, family='monospace',
            fontweight='bold' if c == n - 1 else 'normal')
ax.text(xy(0, 0)[0], -0.85, 'caption  "a person walks forward, then sits down."  →  9 word pieces + end token = 10 Qwen tokens',
        ha='left', va='top', fontsize=10, color=MUTED)

# causal attention into the last token (layer 35 -> layer 36)
r35, r36 = 4, 5
tx, ty = xy(n - 1, r36)
for c in range(n):
    sx, sy = xy(c, r35)
    ax.add_patch(FancyArrowPatch((sx + W / 2, sy + H + 0.03), (tx + W / 2, ty - 0.03), arrowstyle='-|>',
                                 mutation_scale=10, lw=1.0, color=ORANGE, alpha=0.3 + 0.7 * (c == n - 1),
                                 shrinkA=0, shrinkB=0))
ax.text(-0.25, xy(0, r35)[1] + H + 0.62, 'causal attention:\nthe end token sees every token\nbefore it, so only it has\n'
        'read the whole caption', ha='right', va='center', fontsize=9.5, color=ORANGE, linespacing=1.25)

# right-hand annotations
ax_x = n * (W + GX) + 0.25
top = xy(0, r36)[1]
ax.text(ax_x + 0.45, top + H + 0.55, 'E005 — sentence vector', fontsize=11.5, color=INK, fontweight='bold', va='bottom')
ax.add_patch(FancyBboxPatch((ax_x + 0.45, top + H + 0.12), 0.32, 0.32, boxstyle='round,pad=0,rounding_size=0.05',
                            fc='#fde3d5', ec=ORANGE, lw=2.2))
ax.text(ax_x + 0.9, top + H + 0.28, 'last token, last layer: 1 × 2560', fontsize=10, color=INK, va='center')
ax.text(ax_x + 0.45, top - 0.05, 'E005b — per-word features', fontsize=11.5, color=INK, fontweight='bold', va='bottom')
ax.add_patch(FancyBboxPatch((ax_x + 0.45, top - 0.5), 0.32, 0.32, boxstyle='round,pad=0,rounding_size=0.05',
                            fc='#d7e7f9', ec=BLUE, lw=2.0))
ax.text(ax_x + 0.9, top - 0.6, 'every token, last layer: T × 2560\n(here T = 10, incl. <|endoftext|>;\nE005b also keeps the sentence vector)', fontsize=10,
        color=INK, va='center')
ax.text(ax_x + 0.45, xy(0, 1)[1] + 0.2,
        '37 hidden states per token\n= word-embedding output\n   + 36 transformer layers\n\n'
        'each box = one 2560-D vector\n\nE005/E005b: PCA → 512-D\nE005c: learned 2560 → 512',
        fontsize=9.5, color=MUTED, va='bottom', linespacing=1.35)

ax.text(-3.2, len(ROWS) * (H + GY) + 2.4, 'Qwen3-Embedding-4B: one sentence vector, or one vector per word',
        fontsize=15, color=INK, fontweight='bold', va='top')
ax.text(-3.2, len(ROWS) * (H + GY) + 1.55, 'The model is a decoder (causal). Its sentence embedding is the last hidden '
        'state of the end token;\nthe same forward pass also gives a hidden state for every word piece.',
        fontsize=10.5, color=MUTED, va='top')
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, bbox_inches='tight', facecolor='white')
print('wrote', OUT)
