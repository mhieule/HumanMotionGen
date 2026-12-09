"""E005b vs E005 (main contrast), with E003 for reference (spec section 6). Run from the repo root:
    baselines/mdm/.venv/bin/python experiments/text_tokens/compare.py            # writes RESULTS.md + plot
    baselines/mdm/.venv/bin/python experiments/text_tokens/compare.py --brief    # short summary to stdout
Reads only what the harness writes (<run>/eval/..., <run>/vis_all, <run>/vis_order). Safe at any time:
rows say "pending" until the data exists.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/visualize'))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # order_checks
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('e005_compare', ROOT / 'experiments/text_encoder/compare.py')
_e005 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e005)
METRICS, WINDOW, SAVE = _e005.METRICS, _e005.WINDOW, _e005.SAVE
bench, boot_diff, steps_of, val_loss = _e005.bench, _e005.boot_diff, _e005.steps_of, _e005.val_loss
window_rows, qualitative = _e005.window_rows, _e005.qualitative

RUNS = {'E003': SAVE / 'E003_mdm50_baseline', 'E005': SAVE / 'E005_qwen4b_text', 'E005b': SAVE / 'E005b_qwen4b_tokens'}
LABEL = {'E003': 'E003 (CLIP vector)', 'E005': 'E005 (Qwen vector)', 'E005b': 'E005b (Qwen vector + tokens)'}
SPEC = 'docs/superpowers/specs/2026-12-09-e005b-qwen-token-text-design.md'


def fmt_window(rows, a, b):
    out = [f'| Metric | {LABEL[a]} | {LABEL[b]} | Δ {b}−{a} [95% CI] | |', '|---|---|---|---|---|']
    for r in rows:
        out.append(f"| {r['label']} | {r['a']:.3f} | {r['b']:.3f} | {r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['verdict']} |")
    return out


def m(run, key, s, split='val', w='ema', sampler='cfg2.5'):
    x = bench(run, split, w, sampler, s)
    return np.mean(METRICS[key][1](x)) if x else None


def step_table(steps):
    cols = [('fid', 'FID', 3), ('r3', 'R@3', 3), ('tmr', 'TMR', 3), ('slide', 'slide', 2)]
    head = '| step | ' + ' | '.join(f'{c} {r}' for _, c, _ in cols for r in ('E003', 'E005', 'E005b')) + ' |'
    out = [head, '|' + '---|' * (1 + 3 * len(cols))]
    for s in steps:
        cells = []
        for key, _, nd in cols:
            for r in ('E003', 'E005', 'E005b'):
                v = m(RUNS[r], key, s)
                cells.append('—' if v is None else f'{v:.{nd}f}')
        out.append(f'| {s // 1000}k | ' + ' | '.join(cells) + ' |')
    return out


def order_checks():
    """Paired pass rates on the order prompts (vis_order) for all three runs."""
    from order_checks import ORDER_CHECKS, run_order_check
    data = {}
    for r, path in RUNS.items():
        d = path / 'vis_order'
        if not (d / 'samples.npz').exists():
            return None
        data[r] = (np.load(d / 'samples.npz'), json.loads((d / 'scores.json').read_text()))
    S = data['E005b'][0]
    steps = [int(x) for x in S['steps']]
    seeds = [int(x) for x in S['seeds']]
    rows, pooled = [], {r: [] for r in RUNS}
    for k, text in zip(S['keys'], S['texts']):
        if k not in ORDER_CHECKS:
            continue
        row = dict(key=k, text=str(text), check=ORDER_CHECKS[k][0])
        for r, (A, sc) in data.items():
            p = [run_order_check(k, A[f'{s}/{sd}/{k}']) for s in steps for sd in seeds]
            row[r] = p
            pooled[r] += p
        rows.append(row)
    return dict(steps=steps, seeds=seeds, rows=rows, pooled=pooled)


def plot(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    colors = {'E003': '#2a78d6', 'E005': '#d6532a', 'E005b': '#2a9d5c'}
    panels = [('fid', 'FID (val, EMA, CFG 2.5)'), ('r3', 'R@3'), ('tmr', 'TMR sim'), ('loss', 'held-out loss (val, cond)')]
    for ax, (key, title) in zip(axes, panels):
        for r, run in RUNS.items():
            if key == 'loss':
                xs = sorted(int(p.stem[1:]) for p in (run / 'eval' / 'val_loss').glob('s*.json'))
                xs = [s for s in xs if s <= 200_000]
                ys = [val_loss(run, s) for s in xs]
            else:
                xs = [s for s in steps_of(run) if s <= 200_000]
                ys = [m(run, key, s) for s in xs]
            if xs:
                ax.plot(np.array(xs) / 1000, ys, '-o', ms=2.5, lw=1.4, color=colors[r], label=LABEL[r])
        ax.axvspan(170, 200, color='#e4e3df', alpha=0.6, lw=0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('step (k)')
        ax.grid(alpha=0.3)
        if key in ('fid', 'loss'):
            ax.set_yscale('log')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/text_tokens/RESULTS.md')
    ap.add_argument('--brief', action='store_true')
    a = ap.parse_args()
    E3, E5, E5b = RUNS['E003'], RUNS['E005'], RUNS['E005b']
    common = [s for s in steps_of(E5b) if s in set(steps_of(E5))]
    win, win_ok = window_rows(E5, E5b, 'ema', 'cfg2.5', WINDOW)
    if a.brief:
        print('\n'.join(step_table(common[-6:])) if common else 'no evaluated E005b checkpoint yet')
        if win_ok:
            print('\nwindow 170k-200k (val, EMA, CFG 2.5), E005b vs E005:')
            print('\n'.join(fmt_window(win, 'E005', 'E005b')))
        return

    lines = ['# E005b vs E005: Qwen token sequence added to the pooled Qwen vector', '',
             f'Generated {time.strftime("%Y-%m-%d %H:%M")} by `experiments/text_tokens/compare.py`; design: `{SPEC}`. '
             'E005b = E005 + the caption\'s Qwen tokens (PCA-512) in the encoder input; same recipe, seed and starting '
             'weights. One seed per run. E003 (CLIP) shown for reference.', '',
             '![E005b vs E005 vs E003](plots/compare.png)', '',
             '## Window 170k–200k, E005b vs E005 (val split, EMA weights, CFG 2.5; 4 checkpoints × 3 reps)', '']
    lines += fmt_window(win, 'E005', 'E005b') if win_ok else ['Pending: needs val evaluations at 170k–200k in both runs.']
    raw, raw_ok = window_rows(E5, E5b, 'raw', 'cfg2.5', WINDOW)
    if raw_ok:
        lines += ['', '**Raw weights** (secondary):', ''] + fmt_window(raw, 'E005', 'E005b')
    apg, apg_ok = window_rows(E5, E5b, 'ema', 'apg4', [200_000])
    if apg_ok:
        lines += ['', '**APG (scale 4, η 0) at 200k** (secondary; one checkpoint):', ''] + fmt_window(apg, 'E005', 'E005b')
    tb, tc = bench(E5, 'test', 'ema', 'cfg2.5', 200_000), bench(E5b, 'test', 'ema', 'cfg2.5', 200_000)
    if tb and tc:
        lines += ['', '## Test split at 200k (EMA, CFG 2.5, 20 reps)', '', '| Metric | E005 | E005b | Δ [95% CI] |', '|---|---|---|---|']
        for key, (label, get, _) in METRICS.items():
            d, lo, hi = boot_diff(get(tc), get(tb))
            lines.append(f'| {label} | {np.mean(get(tb)):.3f} | {np.mean(get(tc)):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |')

    oc = order_checks()
    qual = qualitative(E5, E5b)
    lines += ['', '## Predictions (written before the run) and what happened', '']
    if oc:
        pb, pc = oc['pooled']['E005'], oc['pooled']['E005b']
        d, lo, hi = boot_diff(pc, pb)
        lines.append(f"- Order checks pooled up clearly (≥ 70%): E003 {np.mean(oc['pooled']['E003']):.0%}, "
                     f"E005 {np.mean(pb):.0%} → E005b {np.mean(pc):.0%}, Δ {d:+.0%} [{lo:+.0%}, {hi:+.0%}]")
    else:
        lines.append('- Order checks: **pending** (vis_order is sampled after training).')
    if qual:
        q = {r['key']: r for r in qual['rows']}
        pv = lambda k: (f"{q[k]['pa']:.0%} → {q[k]['pb']:.0%}, Δ {q[k]['pd'][0]:+.0%} [{q[k]['pd'][1]:+.0%}, {q[k]['pd'][2]:+.0%}]"
                        if k in q and 'pa' in q[k] else 'n/a')
        lines += [f"- Sit-then-stand up: {pv('sitstand')}", f"- 3 jumps then turn: {pv('jump3walk')}",
                  f"- Right-leg kick up (≥ 80%): {pv('kickpunch')}", f"- 3 squats unchanged: {pv('squat3')}",
                  f"- Jumping jack (E005 regression vs E003): {pv('jjack')}"]
    else:
        lines.append('- 18-prompt checks: **pending** (E005b vis_all is sampled after training).')
    if win_ok:
        g = {r['key']: r for r in win}
        v = lambda r: f"{r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] → {r['verdict']}"
        lines += [f"- R@3 ≈ or slightly better: {v(g['r3'])}", f"- FID ≈: {v(g['fid'])}",
                  f"- TMR sim ≈ or slightly better: {v(g['tmr'])}", f"- Diversity: {v(g['div'])}",
                  f"- Foot sliding: {v(g['slide'])}"]
        if oc:
            order_up = lo > 0
            keep = order_up and not (g['fid']['lo'] > 0) and not (g['r3']['hi'] < 0)
            lines.append(f"\n**Decision rule** (keep the token path if the pooled order checks improve beyond their CI and "
                         f"neither FID nor R@3 is worse beyond its CI): **{'met' if keep else 'not met'}** "
                         f"(order {'up' if order_up else 'not up beyond CI'}; FID {g['fid']['verdict']}; R@3 {g['r3']['verdict']}).")
    if oc:
        lines += ['', f"## Order checks at {', '.join(f'{s // 1000}k' for s in oc['steps'])} "
                      f"(seeds {oc['seeds'][0]}–{oc['seeds'][-1]}, same noise in all runs)", '',
                  '| Prompt | Check | E003 | E005 | E005b | Δ E005b−E005 [95% CI] |', '|---|---|---|---|---|---|']
        for r in oc['rows']:
            d, lo, hi = boot_diff(r['E005b'], r['E005'])
            lines.append(f"| {r['text']} | {r['check']} | {np.mean(r['E003']):.0%} | {np.mean(r['E005']):.0%} | "
                         f"{np.mean(r['E005b']):.0%} | {d:+.0%} [{lo:+.0%}, {hi:+.0%}] |")
    if qual:
        lines += ['', f"## 18-prompt checks at {', '.join(f'{s // 1000}k' for s in qual['steps'])}, E005b vs E005 "
                      f"(seeds {qual['seeds'][0]}–{qual['seeds'][-1]}, paired)", '',
                  '| Prompt | Check | E005 | E005b | Δ [95% CI] | TMR E005 | TMR E005b | Δ TMR |', '|---|---|---|---|---|---|---|---|']
        for r in qual['rows']:
            t = qual['texts'][r['key']]
            t = t if len(t) <= 50 else t[:49] + '…'
            pc = (f"{r['pa']:.0%} | {r['pb']:.0%} | {r['pd'][0]:+.0%} [{r['pd'][1]:+.0%}, {r['pd'][2]:+.0%}]"
                  if 'pa' in r else '— | — | —')
            lines.append(f"| {t} | {r.get('check', '(no check)')} | {pc} | {r['ta']:.2f} | {r['tb']:.2f} | {r['td'][0]:+.2f} |")
    lines += ['', '## Every evaluated step (val, EMA, CFG 2.5)', ''] + (step_table(common) if common else ['None yet.'])
    lines += ['', '**Caveats:** one seed per run; TMR shares training data with the benchmark evaluator; E005b sees '
                  'longer sequences, so its noise and dropout streams are not paired with E005 after step 0 '
                  '(data order and starting weights are).']
    a.out.write_text('\n'.join(lines) + '\n')
    (a.out.parent / 'plots').mkdir(exist_ok=True)
    plot(a.out.parent / 'plots' / 'compare.png')
    print(f'wrote {a.out} ({len(common)} common steps, window {"complete" if win_ok else "pending"}, '
          f'order checks {"in" if oc else "pending"}, 18-prompt checks {"in" if qual else "pending"})')


if __name__ == '__main__':
    main()
