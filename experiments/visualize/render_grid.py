"""Render side-by-side skeleton videos from sample_checkpoints.py output.

    python experiments/visualize/render_grid.py --samples <dir>/samples.npz --out <video dir> \
        --steps 200000 600000 750000 [--seeds 0 1] [--keys ccw sitstand] [--name compare] [--gt]

One MP4 per prompt: rows = seeds, columns = [ground truth] + checkpoints. The camera is fixed per
panel and covers the whole root path (so drift and turning direction are visible); the floor
trace shows where the pelvis went. All panels play in sync and freeze on their last frame.
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

FPS = 20
CHAIN = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
COLORS = ['#d62728', '#1f77b4', '#222222', '#d62728', '#1f77b4']  # right = red, left = blue
WIDTHS = [2.5, 2.5, 3.0, 2.0, 2.0]


def label(step):
    return f'{step // 1000}k' if step % 1000 == 0 else str(step)


def panel(ax, j, title, color):
    """Set up one 3D panel; returns an update(frame) function. j: [T, 22, 3], y up."""
    root = j[:, 0, [0, 2]]
    c = (root.max(0) + root.min(0)) / 2
    r = max(1.1, (root.max(0) - root.min(0)).max() / 2 + 0.7)
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(0, max(2.0, j[..., 1].max() + 0.1))
    ax.set_box_aspect((1, 1, max(2.0, j[..., 1].max() + 0.1) / (2 * r)))
    ax.view_init(elev=22, azim=-60)
    ax.set_axis_off()
    ax.set_title(title, fontsize=11, color=color, fontweight='bold', pad=-2)
    g = np.linspace(-r, r, 7)
    for v in g:  # floor grid
        ax.plot([c[0] + v] * 2, [c[1] - r, c[1] + r], [0, 0], color='#dddddd', lw=0.6)
        ax.plot([c[0] - r, c[0] + r], [c[1] + v] * 2, [0, 0], color='#dddddd', lw=0.6)
    ax.plot(root[:1, 0], root[:1, 1], [0], 'o', color='#2ca02c', ms=4)  # start marker
    trace, = ax.plot([], [], [], color='#ff7f0e', lw=1.2)
    bones = [ax.plot([], [], [], color=col, lw=w, solid_capstyle='round')[0] for col, w in zip(COLORS, WIDTHS)]

    def update(f):
        f = min(f, len(j) - 1)
        trace.set_data_3d(root[:f + 1, 0], root[:f + 1, 1], np.zeros(f + 1))
        for b, ch in zip(bones, CHAIN):
            p = j[f, ch]
            b.set_data_3d(p[:, 0], p[:, 2], p[:, 1])
    return update


def render(job):
    path, text, rows, n_frames = job
    nr, nc = len(rows), max(len(r) for r in rows)
    fig = plt.figure(figsize=(2.6 * nc, 2.8 * nr + 0.5), dpi=80)
    fig.suptitle(text, fontsize=12, wrap=True)
    ups = []
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row):
            if cell is None:
                continue
            j, title, color = cell
            ax = fig.add_subplot(nr, nc, ri * nc + ci + 1, projection='3d')
            ups.append(panel(ax, j, title, color))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9 if nr == 1 else 0.93, wspace=0, hspace=0.05)
    w = FFMpegWriter(fps=FPS, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '28'])
    with w.saving(fig, path, dpi=80):
        for f in range(n_frames + FPS):  # hold the last frame for 1 s
            for u in ups:
                u(f)
            w.grab_frame()
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, nargs='+', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--keys', nargs='*')
    ap.add_argument('--name', default='compare')
    ap.add_argument('--no_gt', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    d = np.load(a.samples)
    keys, texts = list(d['keys']), list(d['texts'])
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for key in a.keys or keys:
        text = texts[keys.index(key)]
        has_gt = f'gt/{key}' in d.files and not a.no_gt
        rows = []
        for si, seed in enumerate(a.seeds):
            row = []
            if has_gt:
                row.append((d[f'gt/{key}'], 'ground truth', '#2ca02c') if si == 0 else None)
            row += [(d[f'{s}/{seed}/{key}'], f'{label(s)}' + (f' · seed {seed}' if len(a.seeds) > 1 else ''), '#333333')
                    for s in a.steps]
            rows.append(row)
        n = max(len(c[0]) for r in rows for c in r if c is not None)
        jobs.append((str(a.out / f'{a.name}_{key}.mp4'), text, rows, n))
    with Pool(a.workers) as p:
        for path in p.imap_unordered(render, jobs):
            print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
