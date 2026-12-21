"""Meeting 07 diagram: how E005d feeds the Qwen word tokens to MDM (cross-attention in every layer, LingBot/Wan
style) compared with E005b (word tokens inside the encoder sequence). Matches experiments/text_xattn/text_xattn.py.
    python3 scripts/meeting07_xattn_diagram.py  ->  vault/99 Attachments/meeting07/e005d_xattn.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'vault/99 Attachments/meeting07/e005d_xattn.png'
INK, MUTE = '#10131a', '#5b6170'
BLUE, BLUE_L = '#257de0', '#dcebfb'        # motion frames
ORANGE, ORANGE_L = '#f47230', '#fde6da'    # text
GREY_L = '#eef0f3'

fig, ax = plt.subplots(figsize=(14, 7.6), dpi=140)
ax.set_xlim(0, 140); ax.set_ylim(0, 76); ax.axis('off')


def box(x, y, w, h, text, fc=GREY_L, ec='#c4c8cf', lw=1.2, fs=10, color=INK, weight='normal', ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=color, weight=weight)


def arrow(x1, y1, x2, y2, color=MUTE, lw=1.4, text=None, tx=0, ty=0, fs=9, rad=0.0):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, shrinkA=0, shrinkB=0,
                                connectionstyle=f'arc3,rad={rad}'))
    if text:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, fontsize=fs, color=color, ha='center', va='center')


def tokens(x, y, labels, fc, ec, w=4.6, h=3.4, gap=0.6, fs=9):
    for i, t in enumerate(labels):
        box(x + i * (w + gap), y, w, h, t, fc=fc, ec=ec, fs=fs)
    return x + len(labels) * (w + gap) - gap


# ---------------- (a) where the text goes ----------------
ax.text(1, 73.5, '(a) Where the word tokens go', fontsize=13, weight='bold', color=INK)

# E005b strip
ax.text(1, 67.5, 'E005b', fontsize=11, weight='bold', color=MUTE)
x = tokens(9, 66, ['cond'], GREY_L, '#c4c8cf')
x = tokens(x + 0.6, 66, ['w₁', '…', 'w_T'], ORANGE_L, ORANGE)
x = tokens(x + 0.6, 66, ['f₁', '…', 'f_F'], BLUE_L, BLUE)
arrow(x + 0.8, 67.7, x + 4.6, 67.7)
box(x + 5.0, 66, 17.5, 3.4, '8 × (self-attn → FFN)', fs=9.5)
ax.text(9, 63.3, 'text and frames share one sequence; words are updated in every layer', fontsize=9, color=MUTE)

# E005d: stack of layers (data flows up), word-token memory on the right feeds every cross-attention
ax.text(1, 57.5, 'E005d', fontsize=11, weight='bold', color=MUTE)
layer_y = [29, 37.5, 49]                    # layer 1 (bottom), layer 2, layer 8
names = ['layer 1', 'layer 2', 'layer 8']
for ly, n in zip(layer_y, names):
    box(20, ly, 41, 5.2, '', fc='white', ec='#c4c8cf')
    ax.text(21.2, ly + 2.6, n, fontsize=9, color=MUTE, va='center')
    box(31, ly + 0.9, 11, 3.4, 'self-attn', fs=9)
    box(44, ly + 0.9, 11, 3.4, 'cross-attn', fc=ORANGE_L, ec=ORANGE, fs=9, weight='bold')
    arrow(42.2, ly + 2.6, 43.8, ly + 2.6, lw=1)
ax.text(36.5, 45.4, '⋮', fontsize=16, color=MUTE, ha='center', va='center')
x = tokens(26, 20.5, ['cond'], GREY_L, '#c4c8cf', w=4.2)
x = tokens(x + 0.6, 20.5, ['f₁', '…', 'f_F'], BLUE_L, BLUE, w=4.2)
arrow(36.5, 24.2, 36.5, 29, color=BLUE, lw=1.8)
arrow(36.5, 34.4, 36.5, 37.5, color=BLUE, lw=1.8)
arrow(36.5, 42.9, 36.5, 44.2, color=BLUE, lw=1.8)
arrow(36.5, 46.6, 36.5, 49, color=BLUE, lw=1.8)
arrow(36.5, 54.4, 36.5, 57.8, color=BLUE, lw=1.8)
box(30, 58, 13, 3.2, 'x̂₀ (frames)', fc=BLUE_L, ec=BLUE, fs=9.5)
ax.text(46, 22.2, 'sequence: cond + frames only (as stock MDM)', fontsize=9, color=MUTE, va='center')
ax.text(45, 59.6, 'each layer: self-attn → cross-attn → FFN (detail in b)', fontsize=9, color=MUTE, va='center')

box(68, 35, 15.5, 11, '', fc=ORANGE_L, ec=ORANGE, lw=1.6)
ax.text(75.75, 43.4, 'word tokens', fontsize=10, weight='bold', ha='center', color=INK)
ax.text(75.75, 40.4, 'w₁ … w_T', fontsize=11, ha='center', color=INK)
ax.text(75.75, 37.3, 'fixed context:\nsame in every layer', fontsize=8.5, ha='center', color=MUTE, va='center')
for ly, rad in zip(layer_y, [-0.15, 0.0, 0.15]):
    arrow(67.8, 40.5, 55.2, ly + 2.6, color=ORANGE, lw=1.3, rad=rad)
ax.text(64.5, 49.5, 'keys,\nvalues', fontsize=9, color=ORANGE, ha='center')

# how the tokens and cond are built
ax.text(1, 15.5, 'Built from the caption (as E005b):', fontsize=9.5, weight='bold', color=INK)
ax.text(1, 11.8, '• word tokens: Qwen3-Embedding-4B last layer, one 2560-D vector per word piece\n'
                 '   → PCA-512 → linear + learned position + type vector;  padding masked', fontsize=9, color=INK, va='center')
ax.text(1, 7.4, '• cond token: timestep embedding + pooled Qwen sentence vector (PCA-512 → linear)', fontsize=9, color=INK, va='center')
ax.text(1, 3.4, '• CFG text dropout (10%): all text keys masked and cross-attn output × 0 → the unconditional model\n'
                '   never sees the caption', fontsize=9, color=INK, va='center')

# ---------------- (b) inside one E005d layer ----------------
ax.plot([86, 86], [3, 74], color='#dfe2e8', lw=1)
ax.text(90, 73.5, '(b) Inside one E005d layer (post-norm)', fontsize=13, weight='bold', color=INK)
cx, w = 104, 26
steps = [(62, 'h  (cond + frames)', BLUE_L, BLUE, 'normal'),
         (52, 'self-attention\nframes ↔ frames', GREY_L, '#c4c8cf', 'normal'),
         (44, 'add & norm', 'white', '#c4c8cf', 'normal'),
         (33, 'cross-attention\nQ = frames,  K, V = word tokens', ORANGE_L, ORANGE, 'bold'),
         (25, 'add & norm', 'white', '#c4c8cf', 'normal'),
         (15, 'feed-forward', GREY_L, '#c4c8cf', 'normal'),
         (7, 'add & norm  →  next layer', 'white', '#c4c8cf', 'normal')]
hs = {62: 3.6, 52: 5.2, 44: 3.2, 33: 6.0, 25: 3.2, 15: 3.6, 7: 3.2}
for y, t, fc, ec, wt in steps:
    box(cx - w / 2, y, w, hs[y], t, fc=fc, ec=ec, fs=9.5, weight=wt, lw=1.8 if ec == ORANGE else 1.2)
for (y1, *_), (y2, *_) in zip(steps, steps[1:]):
    arrow(cx, y1 - 0.3, cx, y2 + hs[y2] + 0.3, color=BLUE, lw=1.6)
ax.text(cx - w / 2 - 1.5, 35.5, 'each block: norm(x + block(x))', fontsize=8.5, color=MUTE, rotation=90, va='center', ha='center')
# text into cross-attn
box(126, 33.6, 12, 4.8, 'w₁ … w_T', fc=ORANGE_L, ec=ORANGE, fs=10)
arrow(126, 36, cx + w / 2 + 0.3, 36, color=ORANGE, lw=1.6)
ax.text(132, 32.2, 'new in E005d:\n4 heads, dropout 0.1\n8 blocks, own seed', fontsize=8.5,
        color=ORANGE, ha='center', va='top')
ax.text(cx + w / 2 + 1, 57, 'stock MDM layer\nweights unchanged', fontsize=8.5, color=MUTE, va='center')
ax.text(cx + w / 2 + 1, 17, 'stock', fontsize=8.5, color=MUTE, va='center')

fig.tight_layout(pad=0.4)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor='white')
print('saved', OUT)
