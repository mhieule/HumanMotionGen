"""E006 (noise scale s=5) vs E005d (s=1, same model); with --run/--name/--s also E006c (s=2.5). Run from the repo root:
    baselines/mdm/.venv/bin/python experiments/noise_scale/compare.py            # RESULTS.md + plots/compare.png
    baselines/mdm/.venv/bin/python experiments/noise_scale/compare.py --brief    # short summary (status.sh)
Safe at any time: interim while the run is going, final once the 170k-200k window and the test split exist.
Inputs: <run>/checks/s*.json (run_checks.py, every 5k), the check samples (physics), <run>/eval/{val,test,val_loss}, checkpoints.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('e005_compare', ROOT / 'experiments/text_encoder/compare.py')
_e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e)
METRICS, SAVE, bench, boot_diff, steps_of, val_loss, window_rows = (
    _e.METRICS, _e.SAVE, _e.bench, _e.boot_diff, _e.steps_of, _e.val_loss, _e.window_rows)

METRICS = {**METRICS, 'jerk': ('Jerk m/s³', lambda m: m['jerk']['values'], False),
           'float': ('Floating %', lambda m: m['float_pct']['values'], False)}
_e.METRICS = METRICS   # window_rows reads the module's METRICS
B, C = SAVE / 'E005d_qwen4b_xattn', SAVE / 'E006_noise_scale5'
NAME, S = 'E006', '5'   # the new run; main() resets these (and C, LABEL, SPEC) from --run/--name/--s (E006c: s=2.5)
LABEL = {'E005b': 'E005d (s=1)', 'E005d': 'E006 (s=5)'}   # keys kept from the E005d script: E005b = reference, E005d = new
WINDOW = [170_000, 180_000, 190_000, 200_000]
CHECK_WINDOW = list(range(170_000, 200_001, 5_000))
SPEC = 'docs/superpowers/specs/2026-12-16-e006-noise-scale-design.md'
sys.path.insert(0, str(ROOT / 'scripts'))
from motion_stats import PARENT, BONE_M  # noqa: E402
PHYS = [('jerk', 'Jerk m/s³ (checks)', False), ('slide_cms', 'Foot slide cm/s (checks)', False),
        ('bone_cm', 'Bone-length error cm (checks)', False)]


def checks(run, step):
    f = run / 'checks' / f's{step:09d}.json'
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return r if r.get('complete') else None


def check_steps(run):
    return sorted(int(p.stem[1:]) for p in (run / 'checks').glob('s*.json') if checks(run, int(p.stem[1:])))


def paired(steps, kind='passed', sets=('prompts', 'order')):
    """Per-sample (E005b, E005d) values over the given steps, paired by (step, set, prompt, seed)."""
    b, c = [], []
    for s in steps:
        rb, rc = checks(B, s), checks(C, s)
        for n in sets:
            for k, v in rb[n].items():
                for x, y in zip(v[kind], rc[n][k][kind]):
                    if x is not None and y is not None:
                        b.append(float(x)); c.append(float(y))
    return np.array(b), np.array(c)


def phys_samples(run, step, key):
    """Per-sample physics of the check samples, in a fixed order: jerk and slide from scores.json (float32 joints),
    bone length from samples.npz (float16) for both runs alike."""
    out = []
    for n in ('prompts', 'order'):
        d = run / 'checks' / f's{step:09d}' / n
        sc = json.loads((d / 'scores.json').read_text())['samples']
        A = np.load(d / 'samples.npz') if key == 'bone_cm' else None
        for k in sorted(sc):
            if key == 'bone_cm':
                j = A[k].astype(np.float32)
                out.append(float(np.abs(np.linalg.norm(j[:, 1:] - j[:, PARENT[1:]], axis=2) - BONE_M).mean() * 100))
            else:
                out.append(sc[k][key])
    return np.array(out, dtype=float)


def phys_rows(steps):
    rows = []
    for key, label, _ in PHYS:
        b = np.concatenate([phys_samples(B, s, key) for s in steps])
        c = np.concatenate([phys_samples(C, s, key) for s in steps])
        ok = np.isfinite(b) & np.isfinite(c)
        rows.append((label, b[ok].mean(), c[ok].mean(), *paired_diff(b[ok], c[ok]), 'num', False))
    return rows


def paired_diff(b, c, n=4000, rng=np.random.default_rng(0)):
    d = c - b
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def check_rows(steps):
    rows = []
    for n, label in [('prompts', '18-prompt checks, pooled'), ('order', 'order checks, pooled')]:
        b, c = paired(steps, 'passed', (n,))
        rows.append((label, b.mean(), c.mean(), *paired_diff(b, c), 'pct', True))
    for n, label in [('prompts', 'TMR sim, 18 prompts'), ('order', 'TMR sim, order prompts')]:
        b, c = paired(steps, 'tmr', (n,))
        rows.append((label, b.mean(), c.mean(), *paired_diff(b, c), 'num', True))
    return rows + phys_rows(steps)


def verdict(d, lo, hi, higher_better=True):
    if lo <= 0 <= hi:
        return '≈'
    return 'better' if (d > 0) == higher_better else 'worse'


def fmt_check_rows(rows):
    out = [f'| | {LABEL["E005b"]} | {LABEL["E005d"]} | Δ [95% CI] | |', '|---|---|---|---|---|']
    for label, b, c, d, lo, hi, kind, hib in rows:
        f = (lambda v: f'{v:.0%}', lambda v: f'{v:+.1%}') if kind == 'pct' else (lambda v: f'{v:.3f}', lambda v: f'{v:+.3f}')
        out.append(f'| {label} | {f[0](b)} | {f[0](c)} | {f[1](d)} [{f[1](lo)}, {f[1](hi)}] | {verdict(d, lo, hi, hib)} |')
    return out


def step_rows(steps):
    n = f's={S}'
    out = [f'| step | prompt checks s=1 | {n} | order checks s=1 | {n} | TMR (prompts) s=1 | {n} | jerk s=1 | {n} | bone cm s=1 | {n} |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for s in steps:
        rb, rc = checks(B, s), checks(C, s)
        jb, jc = phys_samples(B, s, 'jerk').mean(), phys_samples(C, s, 'jerk').mean()
        bb, bc = phys_samples(B, s, 'bone_cm').mean(), phys_samples(C, s, 'bone_cm').mean()
        out.append(f"| {s // 1000}k | {rb['pooled']['prompts']:.0%} | {rc['pooled']['prompts']:.0%} | "
                   f"{rb['pooled']['order']:.0%} | {rc['pooled']['order']:.0%} | "
                   f"{rb['tmr_mean']['prompts']:.3f} | {rc['tmr_mean']['prompts']:.3f} | {jb:.0f} | {jc:.0f} | {bb:.2f} | {bc:.2f} |")
    return out


def bench_rows(steps):
    keys = ['fid', 'r3', 'tmr', 'mm', 'slide', 'jerk']
    out = ['| step | ' + ' | '.join(f'{METRICS[k][0]} s=1 | s={S}' for k in keys) + f' | held-out loss s=1 | s={S} |',
           '|' + '---|' * (1 + 2 * len(keys) + 2)]
    for s in steps:
        cells = []
        for k in keys:
            for run in (B, C):
                x = bench(run, 'val', 'ema', 'cfg2.5', s)
                cells.append('—' if not x else f'{np.mean(METRICS[k][1](x)):.3f}')
        for run in (B, C):
            v = val_loss(run, s)
            cells.append('—' if v is None else f'{v:.4f}')
        out.append(f'| {s // 1000}k | ' + ' | '.join(cells) + ' |')
    return out


def fmt_window(rows):
    out = [f'| Metric | {LABEL["E005b"]} | {LABEL["E005d"]} | Δ {NAME}−E005d [95% CI] | |', '|---|---|---|---|---|']
    for r in rows:
        out.append(f"| {r['label']} | {r['a']:.3f} | {r['b']:.3f} | {r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['verdict']} |")
    return out


def plot(path, csteps, bsteps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(21, 3.6))
    col = {'E005b': '#c9612a', 'E005d': '#3a6ea5'}
    for run, name in [(B, 'E005b'), (C, 'E005d')]:
        xs = [s for s in check_steps(run) if s <= 200_000]
        for ax, (n, f) in zip(axes[:3], [('prompts', 'pooled'), ('order', 'pooled'), ('prompts', 'tmr_mean')]):
            ax.plot(np.array(xs) / 1000, [checks(run, s)[f][n] * (100 if f == 'pooled' else 1) for s in xs],
                    '-o', ms=2, lw=1.3, color=col[name], label=LABEL[name])
        axes[4].plot(np.array(xs) / 1000, [phys_samples(run, s, 'jerk').mean() for s in xs],
                     '-o', ms=2, lw=1.3, color=col[name], label=LABEL[name])
        ys = [(s, bench(run, 'val', 'ema', 'cfg2.5', s)) for s in bsteps]
        ys = [(s, np.mean(METRICS['fid'][1](x))) for s, x in ys if x]
        if ys:
            axes[3].plot([s / 1000 for s, _ in ys], [v for _, v in ys], '-o', ms=3, lw=1.3, color=col[name], label=LABEL[name])
    for ax, t in zip(axes, ['18-prompt checks, pass % (every 5k)', 'order checks, pass % (every 5k)',
                            'TMR sim, 18 prompts (every 5k)', 'FID (val, EMA; 50k/100k/150k + window)',
                            'jerk m/s³, check samples (every 5k)']):
        ax.set_title(t, fontsize=10); ax.set_xlabel('step (k)'); ax.grid(alpha=0.3)
        ax.axvspan(170, 200, color='#e4e3df', alpha=0.6, lw=0)
    axes[3].set_yscale('log')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    global C, NAME, S, LABEL, SPEC
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/noise_scale/RESULTS.md')
    ap.add_argument('--brief', action='store_true')
    ap.add_argument('--run', default='E006_noise_scale5', help='new run under mdm_assets/save')
    ap.add_argument('--name', default='E006')
    ap.add_argument('--s', default='5', help='its noise scale, as written in labels')
    ap.add_argument('--spec', default=SPEC)
    ap.add_argument('--plot', type=Path, default=ROOT / 'experiments/noise_scale/plots/compare.png')
    ap.add_argument('--slide_rule', action='store_true',
                    help='decision rule also counts foot sliding (benchmark window) as "worse" (E007 onwards)')
    a = ap.parse_args()
    C, NAME, S, SPEC = SAVE / a.run, a.name, a.s, a.spec
    LABEL = {'E005b': 'E005d (s=1)', 'E005d': f'{NAME} (s={S})'}
    snr = f'{float(S) ** 2:g}'
    cs = [s for s in check_steps(C) if s in set(check_steps(B))]
    bs = [s for s in steps_of(C) if s in set(steps_of(B))]
    final_checks = all(s in cs for s in CHECK_WINDOW)
    cwin = CHECK_WINDOW if final_checks else cs[-6:]
    crows = check_rows(cwin) if cwin else []
    win, win_ok = window_rows(B, C, 'ema', 'cfg2.5', WINDOW)
    for r in win:
        r['label'] = r['label']
    cw = f"{cwin[0] // 1000}k–{cwin[-1] // 1000}k" if cwin else ''

    if a.brief:
        if cs:
            print('\n'.join(step_rows(cs[-4:])))
            print(f'\nchecks {cw} ({len(cwin)} checkpoints x 300 samples, paired with E005d):')
            print('\n'.join(fmt_check_rows(crows)))
        else:
            print(f'no {NAME} checks yet')
        if bs:
            print('\n' + '\n'.join(bench_rows(bs)))
        if win_ok:
            print('\nwindow 170k-200k (val, EMA):\n' + '\n'.join(fmt_window(win)))
        return

    status = 'final' if (win_ok and final_checks) else 'INTERIM (run still going)'
    lines = [f'# {NAME} vs E005d: noise scale s={S} vs s=1 (same model) — {status}', '',
             f'Generated {time.strftime("%Y-%m-%d %H:%M")} by `experiments/noise_scale/compare.py`; design: `{SPEC}`. '
             'Same model, seed, data order and starting weights; only the noise level the network sees changes '
             f'(every SNR / {snr}). One seed per run. Checks: 18 + 12 order prompts × seeds 0–9 every 5k, same noise in both runs.', '',
             f'![{NAME} vs E005d](plots/{a.plot.name})', '']
    lines += [f'## Prompt and order checks, {cw} ({len(cwin)} checkpoints, paired per sample)', '']
    lines += fmt_check_rows(crows) if crows else ['Pending.']
    lines += ['', '## Benchmark (val, EMA weights, CFG 2.5)', '']
    if win_ok:
        lines += ['**Window 170k–200k** (4 checkpoints × 3 reps):', ''] + fmt_window(win) + ['']
    lines += bench_rows(bs) if bs else ['No common evaluated checkpoint yet (first at 50k).']
    tb, tc = bench(B, 'test', 'ema', 'cfg2.5', 200_000), bench(C, 'test', 'ema', 'cfg2.5', 200_000)
    if tb and tc:
        lines += ['', '## Test split at 200k (EMA, 20 reps)', '', f'| Metric | E005d (s=1) | {LABEL["E005d"]} | Δ [95% CI] |', '|---|---|---|---|']
        for key, (label, get, _) in METRICS.items():
            d, lo, hi = boot_diff(get(tc), get(tb))
            lines.append(f'| {label} | {np.mean(get(tb)):.3f} | {np.mean(get(tc)):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |')

    lines += ['', '## Predictions (written before the run) and what happened', '']
    if win_ok:
        g = {r['key']: r for r in win}
        v = lambda r: f"{r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] → {r['verdict']}"
        if NAME == 'E006':
            lines += [f"- FID lower by ≥ 10% (≤ {0.9 * g['fid']['a']:.3f}): {v(g['fid'])}",
                      f"- R@3 about equal or better: {v(g['r3'])}", f"- TMR about equal or better: {v(g['tmr'])}",
                      f"- Jerk not worse: {v(g['jerk'])}", f"- Foot sliding about equal: {v(g['slide'])}"]
        else:   # E006c (s=2.5): spec docs/superpowers/specs/2026-12-20-e006c-noise-scale-2.5-design.md
            lines += [f"- FID lower than E005d beyond the CI, about 0.27-0.29 (E006: 0.253): {v(g['fid'])}",
                      f"- R@3 not worse: {v(g['r3'])}", f"- TMR about equal or better: {v(g['tmr'])}",
                      f"- Jerk not worse: {v(g['jerk'])}",
                      f"- Foot sliding at most +0.5 cm/s over E005d (E006: +0.97): {v(g['slide'])}"]
    else:
        lines.append('- Benchmark predictions: pending (window 170k–200k).')
    if crows:
        pred = 'about equal (±5 points)' if NAME == 'E006' else "better than E005d, by less than E006's +8 points"
        lines += [f"- Checks {pred}, {cw}: prompts {crows[0][3]:+.1%} [{crows[0][4]:+.1%}, {crows[0][5]:+.1%}], "
                  f"order {crows[1][3]:+.1%} [{crows[1][4]:+.1%}, {crows[1][5]:+.1%}]; "
                  f"jerk (checks) {crows[4][3]:+.1f} [{crows[4][4]:+.1f}, {crows[4][5]:+.1f}]"]
    if win_ok and final_checks:
        g = {r['key']: r for r in win}
        better = g['fid']['hi'] < 0 or g['r3']['lo'] > 0 or g['tmr']['lo'] > 0
        worse = (g['fid']['lo'] > 0 or g['r3']['hi'] < 0 or g['tmr']['hi'] < 0 or g['jerk']['lo'] > 0
                 or crows[0][5] < 0 or crows[1][5] < 0 or crows[4][4] > 0 or (a.slide_rule and g['slide']['lo'] > 0))
        incl = 'the pooled checks, jerk and foot sliding' if a.slide_rule else 'the pooled checks and jerk'
        lines.append(f"\n**Decision rule** (adopt s={S} only if clearly better on FID, R@3 or TMR beyond "
                     f"the CI and nothing worse beyond its CI, incl. {incl}): "
                     f"**{f'adopt s={S} ({NAME})' if better and not worse else 'keep s=1 (E005d)'}** "
                     f"(clearly better: {'yes' if better else 'no'}; anything worse: {'yes' if worse else 'no'}).")
    else:
        lines.append('\n**Decision rule:** pending until the 170k–200k window is complete (interim numbers above).')
    lines += ['', '## Checks at every 5k step', ''] + (step_rows(cs) if cs else ['None yet.'])
    lines += ['', '**Caveats:** one seed per run; TMR shares training data with the evaluator; only 2 of the 12 order '
                  'checks are validated on real motions; the training/held-out losses are data-space x0 MSE but at a '
                  f'{snr}x lower SNR per timestep, so they are not comparable between the runs (higher for s={S} by design).']
    a.out.write_text('\n'.join(lines) + '\n')
    plot(a.plot, cs, bs)
    print(f'wrote {a.out} ({status}; {len(cs)} paired check steps, {len(bs)} benchmark steps)')


if __name__ == '__main__':
    main()
