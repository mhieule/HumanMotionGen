"""E005d (word tokens through cross-attention) vs E005b (word tokens in the encoder sequence). Spec section 6. Run from the repo root:
    baselines/mdm/.venv/bin/python experiments/text_xattn/compare.py            # RESULTS.md + plots/compare.png
    baselines/mdm/.venv/bin/python experiments/text_xattn/compare.py --brief    # short summary (status.sh)
Safe at any time: interim while the run is going, final once the 170k-200k window and the test split exist.
Inputs: <run>/checks/s*.json (run_checks.py, every 5k; E005b back-filled), <run>/eval/{val,test,val_loss}, checkpoints.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('e005_compare', ROOT / 'experiments/text_encoder/compare.py')
_e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e)
METRICS, SAVE, bench, boot_diff, steps_of, val_loss, window_rows = (
    _e.METRICS, _e.SAVE, _e.bench, _e.boot_diff, _e.steps_of, _e.val_loss, _e.window_rows)

B, C = SAVE / 'E005b_qwen4b_tokens', SAVE / 'E005d_qwen4b_xattn'
LABEL = {'E005b': 'E005b (tokens in sequence)', 'E005d': 'E005d (tokens via cross-attention)'}
WINDOW = [170_000, 180_000, 190_000, 200_000]
CHECK_WINDOW = list(range(170_000, 200_001, 5_000))
SPEC = 'docs/superpowers/specs/2026-12-13-e005d-text-cross-attention-design.md'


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


def paired_diff(b, c, n=4000, rng=np.random.default_rng(0)):
    d = c - b
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def check_rows(steps):
    rows = []
    for n, label in [('prompts', '18-prompt checks, pooled'), ('order', 'order checks, pooled')]:
        b, c = paired(steps, 'passed', (n,))
        rows.append((label, b.mean(), c.mean(), *paired_diff(b, c), 'pct'))
    for n, label in [('prompts', 'TMR sim, 18 prompts'), ('order', 'TMR sim, order prompts')]:
        b, c = paired(steps, 'tmr', (n,))
        rows.append((label, b.mean(), c.mean(), *paired_diff(b, c), 'num'))
    return rows


def verdict(d, lo, hi, higher_better=True):
    if lo <= 0 <= hi:
        return '≈'
    return 'better' if (d > 0) == higher_better else 'worse'


def fmt_check_rows(rows):
    out = [f'| | {LABEL["E005b"]} | {LABEL["E005d"]} | Δ [95% CI] | |', '|---|---|---|---|---|']
    for label, b, c, d, lo, hi, kind in rows:
        f = (lambda v: f'{v:.0%}', lambda v: f'{v:+.1%}') if kind == 'pct' else (lambda v: f'{v:.3f}', lambda v: f'{v:+.3f}')
        out.append(f'| {label} | {f[0](b)} | {f[0](c)} | {f[1](d)} [{f[1](lo)}, {f[1](hi)}] | {verdict(d, lo, hi)} |')
    return out


def step_rows(steps):
    out = ['| step | prompt checks E005b | E005d | order checks E005b | E005d | TMR (prompts) E005b | E005d |',
           '|---|---|---|---|---|---|---|']
    for s in steps:
        rb, rc = checks(B, s), checks(C, s)
        out.append(f"| {s // 1000}k | {rb['pooled']['prompts']:.0%} | {rc['pooled']['prompts']:.0%} | "
                   f"{rb['pooled']['order']:.0%} | {rc['pooled']['order']:.0%} | "
                   f"{rb['tmr_mean']['prompts']:.3f} | {rc['tmr_mean']['prompts']:.3f} |")
    return out


def bench_rows(steps):
    keys = ['fid', 'r3', 'tmr', 'mm', 'slide']
    out = ['| step | ' + ' | '.join(f'{METRICS[k][0]} E005b | E005d' for k in keys) + ' | held-out loss E005b | E005d |',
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
    out = [f'| Metric | {LABEL["E005b"]} | {LABEL["E005d"]} | Δ E005d−E005b [95% CI] | |', '|---|---|---|---|---|']
    for r in rows:
        out.append(f"| {r['label']} | {r['a']:.3f} | {r['b']:.3f} | {r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['verdict']} |")
    return out


def plot(path, csteps, bsteps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    col = {'E005b': '#2a9d5c', 'E005d': '#c9612a'}
    for run, name in [(B, 'E005b'), (C, 'E005d')]:
        xs = [s for s in check_steps(run) if s <= 200_000]
        for ax, (n, f) in zip(axes[:3], [('prompts', 'pooled'), ('order', 'pooled'), ('prompts', 'tmr_mean')]):
            ax.plot(np.array(xs) / 1000, [checks(run, s)[f][n] * (100 if f == 'pooled' else 1) for s in xs],
                    '-o', ms=2, lw=1.3, color=col[name], label=LABEL[name])
        ys = [(s, bench(run, 'val', 'ema', 'cfg2.5', s)) for s in bsteps]
        ys = [(s, np.mean(METRICS['fid'][1](x))) for s, x in ys if x]
        if ys:
            axes[3].plot([s / 1000 for s, _ in ys], [v for _, v in ys], '-o', ms=3, lw=1.3, color=col[name], label=LABEL[name])
    for ax, t in zip(axes, ['18-prompt checks, pass % (every 5k)', 'order checks, pass % (every 5k)',
                            'TMR sim, 18 prompts (every 5k)', 'FID (val, EMA; 50k/100k/150k + window)']):
        ax.set_title(t, fontsize=10); ax.set_xlabel('step (k)'); ax.grid(alpha=0.3)
        ax.axvspan(170, 200, color='#e4e3df', alpha=0.6, lw=0)
    axes[3].set_yscale('log')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/text_xattn/RESULTS.md')
    ap.add_argument('--brief', action='store_true')
    a = ap.parse_args()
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
            print(f'\nchecks {cw} ({len(cwin)} checkpoints x 300 samples, paired with E005b):')
            print('\n'.join(fmt_check_rows(crows)))
        else:
            print('no E005d checks yet')
        if bs:
            print('\n' + '\n'.join(bench_rows(bs)))
        if win_ok:
            print('\nwindow 170k-200k (val, EMA):\n' + '\n'.join(fmt_window(win)))
        return

    status = 'final' if (win_ok and final_checks) else 'INTERIM (run still going)'
    lines = [f'# E005d vs E005b: word tokens through cross-attention vs in the encoder sequence — {status}', '',
             f'Generated {time.strftime("%Y-%m-%d %H:%M")} by `experiments/text_xattn/compare.py`; design: `{SPEC}`. '
             'Same seed, data order and starting weights for every E005b layer (E005d adds 8 cross-attention blocks). One seed per run. '
             'Checks: 18 + 12 order prompts × seeds 0–9 every 5k, same noise in both runs.', '',
             '![E005d vs E005b](plots/compare.png)', '']
    lines += [f'## Prompt and order checks, {cw} ({len(cwin)} checkpoints, paired per sample)', '']
    lines += fmt_check_rows(crows) if crows else ['Pending.']
    lines += ['', '## Benchmark (val, EMA weights, CFG 2.5)', '']
    if win_ok:
        lines += ['**Window 170k–200k** (4 checkpoints × 3 reps):', ''] + fmt_window(win) + ['']
    lines += bench_rows(bs) if bs else ['No common evaluated checkpoint yet (first at 50k).']
    tb, tc = bench(B, 'test', 'ema', 'cfg2.5', 200_000), bench(C, 'test', 'ema', 'cfg2.5', 200_000)
    if tb and tc:
        lines += ['', '## Test split at 200k (EMA, 20 reps)', '', '| Metric | E005b | E005d | Δ [95% CI] |', '|---|---|---|---|']
        for key, (label, get, _) in METRICS.items():
            d, lo, hi = boot_diff(get(tc), get(tb))
            lines.append(f'| {label} | {np.mean(get(tb)):.3f} | {np.mean(get(tc)):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |')

    lines += ['', '## Predictions (written before the run) and what happened', '']
    if win_ok:
        g = {r['key']: r for r in win}
        v = lambda r: f"{r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] → {r['verdict']}"
        lines += [f"- FID about equal (|Δ| < 0.05): {v(g['fid'])}", f"- R@3 about equal (|Δ| < 0.01): {v(g['r3'])}",
                  f"- TMR about equal (|Δ| < 0.01): {v(g['tmr'])}", f"- Foot sliding unchanged: {v(g['slide'])}"]
    else:
        lines.append('- Benchmark predictions: pending (window 170k–200k).')
    if crows:
        lines += [f"- Checks about equal (±5 points), {cw}: prompts {crows[0][3]:+.1%} [{crows[0][4]:+.1%}, {crows[0][5]:+.1%}], "
                  f"order {crows[1][3]:+.1%} [{crows[1][4]:+.1%}, {crows[1][5]:+.1%}]"]
    if win_ok and final_checks:
        g = {r['key']: r for r in win}
        better = g['fid']['hi'] < 0 or g['r3']['lo'] > 0 or g['tmr']['lo'] > 0
        worse = (g['fid']['lo'] > 0 or g['r3']['hi'] < 0 or g['tmr']['hi'] < 0
                 or crows[0][5] < 0 or crows[1][5] < 0)
        lines.append(f"\n**Decision rule** (adopt cross-attention only if clearly better on FID, R@3 or TMR beyond "
                     f"the CI and nothing worse beyond its CI, incl. the pooled checks): "
                     f"**{'adopt cross-attention (E005d)' if better and not worse else 'keep E005b (tokens in sequence)'}** "
                     f"(clearly better: {'yes' if better else 'no'}; anything worse: {'yes' if worse else 'no'}).")
    else:
        lines.append('\n**Decision rule:** pending until the 170k–200k window is complete (interim numbers above).')
    lines += ['', '## Checks at every 5k step', ''] + (step_rows(cs) if cs else ['None yet.'])
    lines += ['', '**Caveats:** one seed per run; TMR shares training data with the evaluator; only 2 of the 12 order '
                  'checks are validated on real motions; E005d has +8.4M parameters (+46%), reported rather than matched.']
    a.out.write_text('\n'.join(lines) + '\n')
    plot(ROOT / 'experiments/text_xattn/plots/compare.png', cs, bs)
    print(f'wrote {a.out} ({status}; {len(cs)} paired check steps, {len(bs)} benchmark steps)')


if __name__ == '__main__':
    main()
