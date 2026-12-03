"""Writes vault/Excalidraw/E005 experiment design.excalidraw.md (editable in Obsidian's Excalidraw plugin).
    python3 experiments/text_encoder/e005_diagram.py
"""
import json
import random
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'vault/Excalidraw/E005 experiment design.excalidraw.md'
rng = random.Random(5)
els, texts = [], []
BLUE, BLUE_BG, ORANGE, ORANGE_BG = '#1971c2', '#d0ebff', '#e8590c', '#ffe8cc'
GREY, GREY_BG, INK, GREEN_BG = '#495057', '#f1f3f5', '#1e1e1e', '#d3f9d8'


def uid():
    return ''.join(rng.choice(string.ascii_letters + string.digits) for _ in range(8))


def base(t, x, y, w, h, stroke=INK, bg='transparent'):
    return dict(id=uid(), type=t, x=x, y=y, width=w, height=h, angle=0, strokeColor=stroke, backgroundColor=bg,
                fillStyle='solid', strokeWidth=2, strokeStyle='solid', roughness=1, opacity=100, groupIds=[],
                frameId=None, roundness=None, seed=rng.randrange(1 << 30), version=1, versionNonce=rng.randrange(1 << 30),
                isDeleted=False, boundElements=[], updated=1, link=None, locked=False)


def text(s, x, y, size=18, color=INK, align='left', container=None, w=None):
    lines = s.split('\n')
    tw = w or max(len(l) for l in lines) * size * 0.55
    th = len(lines) * size * 1.25
    e = base('text', x, y, tw, th, stroke=color)
    e.update(text=s, originalText=s, fontSize=size, fontFamily=5, textAlign=align,
             verticalAlign='middle' if container else 'top', containerId=container, lineHeight=1.25,
             autoResize=True, baseline=int(size * 0.9))
    els.append(e)
    texts.append(e)
    return e


def box(s, x, y, w, h, stroke=GREY, bg=GREY_BG, size=18, dashed=False):
    r = base('rectangle', x, y, w, h, stroke, bg)
    r['roundness'] = {'type': 3}
    if dashed:
        r['strokeStyle'] = 'dashed'
    els.append(r)
    lines = s.split('\n')
    th = len(lines) * size * 1.25
    t = text(s, x + 8, y + (h - th) / 2, size, align='center', container=r['id'], w=w - 16)
    r['boundElements'] = [{'type': 'text', 'id': t['id']}]
    return r


def arrow(x1, y1, x2, y2, color=INK):
    a = base('arrow', x1, y1, x2 - x1, y2 - y1, color)
    a.update(points=[[0, 0], [x2 - x1, y2 - y1]], lastCommittedPoint=None, startArrowhead=None, endArrowhead='arrow',
             startBinding=None, endBinding=None, elbowed=False)
    els.append(a)


text('E005 vs E003: only the 512 numbers per caption change', 0, -150, 34)
text('Everything after the text vector is the same model, the same starting weights and the same training run.', 0, -100, 18, GREY)

# rows
y1, y2, h = 0, 230, 120
text('E003\n(baseline)', -170, y1 + 30, 22, BLUE)
text('E005\n(new)', -170, y2 + 30, 22, ORANGE)
box('caption\n"a person kicks with\ntheir right leg…"', 0, y1, 230, h)
box('caption\n(same text)', 0, y2, 230, h)
arrow(240, y1 + h / 2, 300, y1 + h / 2)
arrow(240, y2 + h / 2, 300, y2 + h / 2)
box('CLIP ViT-B/32\nfrozen · first 20 tokens\n(16% of captions cut)', 300, y1, 300, h, BLUE, BLUE_BG)
box('Qwen3-Embedding-4B\nfrozen · full caption\nprecomputed once (55,870)', 300, y2, 300, h, ORANGE, ORANGE_BG)
arrow(610, y1 + h / 2, 960, y1 + h / 2, BLUE)
text('512-D, length ≈ 10.2', 660, y1 + h / 2 - 32, 16, BLUE)
arrow(610, y2 + h / 2, 650, y2 + h / 2, ORANGE)
box('2560-D → L2 norm → PCA to 512\n(fit on train captions, keeps 95.8%)\n→ scale to CLIP\'s length 10.2', 650, y2 - 5, 300, h + 10, ORANGE, ORANGE_BG, 16)
arrow(960, y2 + h / 2, 1000, y2 + h / 2, ORANGE)
arrow(960, y1 + h / 2, 1000, y1 + h / 2, BLUE)
box('text layer\nLinear 512 → 512\n\nSAME shape, same\nstarting weights,\nsame learning speed', 1000, y1 - 10, 230, y2 + h - y1 + 20, GREY, '#ffffff', 18)
arrow(1240, (y1 + y2 + h) / 2, 1300, (y1 + y2 + h) / 2)
box('MDM (unchanged)\ntransformer encoder\n8 layers · d 512\n+ condition token\n→ motion (x₀)', 1300, (y1 + y2 + h) / 2 - 90, 260, 180, GREY, GREY_BG)

# bottom: what is held fixed, what was checked
box('Held fixed (= E003): seed 10 · data order · starting weights · recipe (lr 1e-4, batch 64, 50 diffusion steps,\n'
    '10% caption dropout, CFG 2.5) · 200k steps (≈ 10 h) · evaluation (val every 5–10k, raw + EMA)',
    0, 430, 1560, 80, GREY, GREY_BG, 18)
box('Checked before launch (24/24): CLIP fed through the new code trains BIT-IDENTICALLY to stock MDM (200 steps) · '
    'same starting weights as E003\nevery train/val/test caption is in the store · an E005 checkpoint cannot be evaluated '
    'as a CLIP model by mistake (and vice versa)',
    0, 530, 1560, 80, '#2f9e44', GREEN_BG, 16)
box('Later (not in E005): use all 2560 dims\n→ wider text layer 2560→512\n(+ lower LR for that layer)', 1300, 200 - 260, 260, 100, GREY, '#ffffff', 15, dashed=True)

doc = {'type': 'excalidraw', 'version': 2, 'source': 'https://github.com/zsviczian/obsidian-excalidraw-plugin',
       'elements': els, 'appState': {'gridSize': None, 'viewBackgroundColor': '#ffffff'}, 'files': {}}
md = ['---', '', 'excalidraw-plugin: parsed', 'tags: [excalidraw]', '', '---',
      "==⚠  Switch to EXCALIDRAW VIEW in the MORE OPTIONS menu of this document. ⚠== You can decompress Drawing data "
      "with the command palette: 'Decompress current Excalidraw file'. For more info check in plugin settings under 'Saving'",
      '', '', '# Excalidraw Data', '', '## Text Elements']
for t in texts:
    md += [f"{t['text']} ^{t['id']}", '']
md += ['%%', '## Drawing', '```json', json.dumps(doc, indent=1, ensure_ascii=False), '```', '%%']
OUT.write_text('\n'.join(md) + '\n')
print(f'wrote {OUT} ({len(els)} elements)')
