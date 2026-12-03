"""E005 vs E003, step for step (spec section 6). Run from the repo root with MDM's venv:
    baselines/mdm/.venv/bin/python experiments/text_encoder/compare.py            # writes RESULTS.md + plot
    baselines/mdm/.venv/bin/python experiments/text_encoder/compare.py --brief    # short summary to stdout

Reads only what the harness already writes: <run>/eval/{val,test,val_loss}/*.json and, when present,
<run>/vis_all (qualitative checks; E005's is made by after_run.sh). Safe to run at any time; the
decision rows say "pending" until the 170k-200k window is evaluated in both runs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SAVE = ROOT / 'mdm_assets/save'
sys.path.insert(0, str(ROOT / 'experiments/visualize'))

WINDOW = [170_000, 180_000, 190_000, 200_000]
QUAL_WINDOW = [175_000, 200_000]
NAMES = {'a': 'E003 (CLIP)', 'b': 'E005 (Qwen)'}
# metric: (label, extractor over one rep's values, higher is better?)
METRICS = {
    'fid': ('FID', lambda m: m['fid']['values'], False),
    'r1': ('R@1', lambda m: [v[0] for v in m['r_precision']['values']], True),
    'r3': ('R@3', lambda m: [v[2] for v in m['r_precision']['values']], True),
    'mm': ('MM-Dist', lambda m: m['matching']['values'], False),
    'div': ('Diversity', lambda m: m['diversity']['values'], None),
    'tmr': ('TMR sim', lambda m: m['tmr_sim']['values'], True),
    'slide': ('Foot slide cm/s', lambda m: m['slide_cms']['values'], False),
}


def boot_diff(b, a, n=4000, rng=np.random.default_rng(0)):
    """mean(b) - mean(a) with a 95% bootstrap CI (independent resampling within each group)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(b, (n, len(b))).mean(1) - rng.choice(a, (n, len(a))).mean(1)
    return b.mean() - a.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def bench(run, split, w, sampler, step):
    f = run / 'eval' / split / f's{step:09d}_{w}_{sampler}.json'
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return r['metrics'] if r.get('complete') else None


def steps_of(run, split='val', w='ema', sampler='cfg2.5'):
    return sorted(int(p.name[1:10]) for p in (run / 'eval' / split).glob(f's*_{w}_{sampler}.json')
                  if bench(run, split, w, sampler, int(p.name[1:10])))


def val_loss(run, step, w='ema'):
    f = run / 'eval' / 'val_loss' / f's{step:09d}.json'
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    r = r.get(w) or r.get('raw')
    return float(np.mean(r['val_cond'])) if r else None


def train_loss_at(run, step):
    f = run / 'train_log.jsonl'
    if not f.exists():
        return None
    best = None
    with open(f) as fh:
        for line in fh:
            r = json.loads(line)
            if r['step'] <= step:
                best = r
            else:
                break
    return best


def window_rows(a, b, w, sampler, steps):
    rows, complete = [], all(bench(r, 'val', w, sampler, s) for r in (a, b) for s in steps)
    if not complete:
        return rows, False
    for key, (label, get, hib) in METRICS.items():
        va = [x for s in steps for x in get(bench(a, 'val', w, sampler, s))]
        vb = [x for s in steps for x in get(bench(b, 'val', w, sampler, s))]
        d, lo, hi = boot_diff(vb, va)
        verdict = '≈' if lo <= 0 <= hi else ('better' if (d > 0) == hib else 'worse') if hib is not None else \
            ('higher' if d > 0 else 'lower')
        rows.append(dict(key=key, label=label, a=np.mean(va), b=np.mean(vb), d=d, lo=lo, hi=hi, verdict=verdict))
    return rows, True


def fmt_window(rows):
    out = ['| Metric | E003 (CLIP) | E005 (Qwen) | Δ E005−E003 [95% CI] | |', '|---|---|---|---|---|']
    for r in rows:
        out.append(f"| {r['label']} | {r['a']:.3f} | {r['b']:.3f} | {r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['verdict']} |")
    return out


def qualitative(a, b):
    """Paired pass rates of the prompt checks (same prompts, seeds and starting noise in both runs)."""
    from checks import CHECKS, run_check
    da, db = a / 'vis_all', b / 'vis_all'
    if not (db / 'samples.npz').exists() or not (da / 'samples.npz').exists():
        return None
    A, B = np.load(da / 'samples.npz'), np.load(db / 'samples.npz')
    sa, sb = json.loads((da / 'scores.json').read_text()), json.loads((db / 'scores.json').read_text())
    steps = [s for s in QUAL_WINDOW if s in set(int(x) for x in A['steps']) & set(int(x) for x in B['steps'])]
    seeds = sorted(set(int(x) for x in A['seeds']) & set(int(x) for x in B['seeds']))
    keys = [k for k in B['keys'] if k in set(A['keys'])]
    if not steps:
        return None
    rows = []
    for k in keys:
        r = dict(key=k)
        if k in CHECKS:
            pa = [run_check(k, A[f'{s}/{sd}/{k}']) for s in steps for sd in seeds]
            pb = [run_check(k, B[f'{s}/{sd}/{k}']) for s in steps for sd in seeds]
            r.update(check=CHECKS[k][0], pa=np.mean(pa), pb=np.mean(pb), pd=boot_diff(pb, pa))
        ta = [sa['samples'][f'{s}/{sd}/{k}']['tmr'] for s in steps for sd in seeds]
        tb = [sb['samples'][f'{s}/{sd}/{k}']['tmr'] for s in steps for sd in seeds]
        r.update(ta=np.mean(ta), tb=np.mean(tb), td=boot_diff(tb, ta))
        rows.append(r)
    return dict(steps=steps, seeds=seeds, rows=rows, texts=dict(zip(B['keys'], B['texts'])))


def plot(path, a, b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    colors = {'a': '#2a78d6', 'b': '#d6532a'}
    panels = [('fid', 'FID (val, EMA, CFG 2.5)'), ('r3', 'R@3'), ('tmr', 'TMR sim'), ('loss', 'held-out loss (val, cond)')]
    for ax, (key, title) in zip(axes, panels):
        for tag, run in (('a', a), ('b', b)):
            if key == 'loss':
                xs = sorted(int(p.stem[1:]) for p in (run / 'eval' / 'val_loss').glob('s*.json'))
                xs = [s for s in xs if s <= 200_000]
                ys = [val_loss(run, s) for s in xs]
            else:
                xs = [s for s in steps_of(run) if s <= 200_000]
                ys = [np.mean(METRICS[key][1](bench(run, 'val', 'ema', 'cfg2.5', s))) for s in xs]
            if xs:
                ax.plot(np.array(xs) / 1000, ys, '-o', ms=2.5, lw=1.4, color=colors[tag], label=NAMES[tag])
        ax.axvspan(170, 200, color='#e4e3df', alpha=0.6, lw=0)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('step (k)')
        ax.grid(alpha=0.3)
        if key in ('fid', 'loss'):
            ax.set_yscale('log')
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def verdicts(win, qual):
    """The predictions written in the spec before the run, each with what the data says."""
    if not win:
        return ['- All predictions: **pending** (needs val evaluations at 170k–200k in both runs).']
    get = {r['key']: r for r in win}
    v = lambda r: f"{r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] → {r['verdict']}"
    out = [f"- R@3 up: {v(get['r3'])}", f"- FID about equal: {v(get['fid'])}",
           f"- Diversity unchanged: {v(get['div'])}", f"- Foot sliding unchanged: {v(get['slide'])}"]
    if qual:
        q = {r['key']: r for r in qual['rows']}
        pv = lambda k: (f"{q[k]['pa']:.0%} → {q[k]['pb']:.0%}, Δ {q[k]['pd'][0]:+.0%} "
                        f"[{q[k]['pd'][1]:+.0%}, {q[k]['pd'][2]:+.0%}]") if k in q and 'pa' in q[k] else 'n/a'
        out += [f"- Right-leg kick check up clearly: {pv('kickpunch')}",
                f"- Counting up: 3 squats {pv('squat3')}; 3 jumps {pv('jump3walk')}",
                f"- Sit-then-stand unchanged: {pv('sitstand')}"]
    else:
        out.append('- Qualitative predictions (kick, counting, sit-stand): **pending** (E005 vis_all is made after training).')
    r3, fid = get['r3'], get['fid']
    keep = (r3['lo'] > 0) and not (fid['lo'] > 0)
    out.append(f"\n**Decision rule** (keep Qwen if R@3 or the counting/left-right checks improve beyond their CI and FID "
               f"is not worse beyond its CI): benchmark part → {'met (R@3 up, FID not worse)' if keep else 'not met by R@3 alone; see checks'}.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', type=Path, default=SAVE / 'E003_mdm50_baseline')
    ap.add_argument('--b', type=Path, default=SAVE / 'E005_qwen4b_text')
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/text_encoder/RESULTS.md')
    ap.add_argument('--brief', action='store_true')
    a = ap.parse_args()
    A, B = a.a, a.b
    common = [s for s in steps_of(B) if s in set(steps_of(A))]
    win, win_ok = window_rows(A, B, 'ema', 'cfg2.5', WINDOW)

    def step_table(steps):
        out = ['| step | FID E003 | FID E005 | R@3 E003 | R@3 E005 | MM E003 | MM E005 | TMR E003 | TMR E005 | val loss E003 | val loss E005 |',
               '|---|---|---|---|---|---|---|---|---|---|---|']
        for s in steps:
            ma, mb = bench(A, 'val', 'ema', 'cfg2.5', s), bench(B, 'val', 'ema', 'cfg2.5', s)
            m = lambda x, k: np.mean(METRICS[k][1](x))
            la, lb = val_loss(A, s), val_loss(B, s)
            out.append(f"| {s // 1000}k | {m(ma, 'fid'):.3f} | {m(mb, 'fid'):.3f} | {m(ma, 'r3'):.3f} | {m(mb, 'r3'):.3f} | "
                       f"{m(ma, 'mm'):.3f} | {m(mb, 'mm'):.3f} | {m(ma, 'tmr'):.3f} | {m(mb, 'tmr'):.3f} | "
                       f"{la if la is None else f'{la:.4f}'} | {lb if lb is None else f'{lb:.4f}'} |")
        return out

    if a.brief:
        print('\n'.join(step_table(common[-6:])) if common else 'no evaluated E005 checkpoint yet')
        if win_ok:
            print('\nwindow 170k-200k (val, EMA, CFG 2.5):')
            print('\n'.join(fmt_window(win)))
        return

    qual = qualitative(A, B)
    lines = [f'# E005 vs E003: Qwen3-Embedding-4B (PCA-512) vs CLIP text vectors',
             f'',
             f'Generated {time.strftime("%Y-%m-%d %H:%M")} by `experiments/text_encoder/compare.py`; '
             f'design: `docs/superpowers/specs/2026-12-03-e005-qwen-text-encoder-design.md`. '
             f'Same recipe, seed and start; only the 512 numbers per caption differ. One seed per run.',
             f'', f'![E005 vs E003](plots/compare.png)', '',
             f'## Window 170k–200k (val split, EMA weights, CFG 2.5; 4 checkpoints × 3 reps)', '']
    lines += fmt_window(win) if win_ok else ['Pending: needs val evaluations at 170k, 180k, 190k and 200k in both runs.']
    raw, raw_ok = window_rows(A, B, 'raw', 'cfg2.5', WINDOW)
    if raw_ok:
        lines += ['', '**Raw weights** (secondary):', ''] + fmt_window(raw)
    apg, apg_ok = window_rows(A, B, 'ema', 'apg4', [200_000])
    if apg_ok:
        lines += ['', '**APG (scale 4, η 0) at 200k** (secondary; one checkpoint):', ''] + fmt_window(apg)
    ta, tb = bench(A, 'test', 'ema', 'cfg2.5', 200_000), bench(B, 'test', 'ema', 'cfg2.5', 200_000)
    if ta and tb:
        lines += ['', '## Test split at 200k (EMA, CFG 2.5, 20 reps)', '', '| Metric | E003 | E005 | Δ [95% CI] |', '|---|---|---|---|']
        for key, (label, get, _) in METRICS.items():
            d, lo, hi = boot_diff(get(tb), get(ta))
            lines.append(f'| {label} | {np.mean(get(ta)):.3f} | {np.mean(get(tb)):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |')
    lines += ['', '## Predictions (written before the run) and what happened', ''] + verdicts(win if win_ok else None, qual)
    if qual:
        lines += ['', f"## Prompt checks at {', '.join(f'{s // 1000}k' for s in qual['steps'])} "
                      f"(seeds {qual['seeds'][0]}–{qual['seeds'][-1]}, paired: same noise in both runs)", '',
                  '| Prompt | Check | E003 | E005 | Δ [95% CI] | TMR E003 | TMR E005 | Δ TMR |', '|---|---|---|---|---|---|---|---|']
        for r in qual['rows']:
            t = qual['texts'][r['key']]
            t = t if len(t) <= 50 else t[:49] + '…'
            pc = (f"{r['pa']:.0%} | {r['pb']:.0%} | {r['pd'][0]:+.0%} [{r['pd'][1]:+.0%}, {r['pd'][2]:+.0%}]"
                  if 'pa' in r else '— | — | —')
            lines.append(f"| {t} | {r.get('check', '(no check)')} | {pc} | {r['ta']:.2f} | {r['tb']:.2f} | {r['td'][0]:+.2f} |")
    lines += ['', '## Every evaluated step (val, EMA, CFG 2.5)', ''] + (step_table(common) if common else ['None yet.'])
    lines += ['', '**Caveats:** one seed per run; TMR shares training data with the benchmark evaluator; the probe used '
                  'hand-written triples; Qwen reads full captions while MDM\'s CLIP truncates 16% of them at 20 tokens.']
    a.out.write_text('\n'.join(lines) + '\n')
    (a.out.parent / 'plots').mkdir(exist_ok=True)
    plot(a.out.parent / 'plots' / 'compare.png', A, B)
    print(f'wrote {a.out} ({len(common)} common steps, window {"complete" if win_ok else "pending"}, '
          f'checks {"in" if qual else "pending"})')


if __name__ == '__main__':
    main()
