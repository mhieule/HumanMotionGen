"""E007 (XYZ, s=5) vs E006 (263-D, s=5: the representation effect) and vs E005d (263-D, s=1: the decision).
Spec docs/superpowers/specs/2026-12-19-e007-xyz-representation-design.md, section 5. Run from the repo root:
    baselines/mdm/.venv/bin/python experiments/xyz_rep/compare.py            # RESULTS.md + plots/compare_*.png
    baselines/mdm/.venv/bin/python experiments/xyz_rep/compare.py --brief    # short summary (status.sh)
Reuses experiments/noise_scale/compare.py (tables, paired bootstrap, plots) with the run pair swapped.
E007's 263-D evaluator numbers are of the motion after HumanML3D's IK (process_file retargets onto the standard
skeleton); the 'raw' rows are physics of the joints the network produced, before IK. For the 263-D runs raw = the
usual numbers (their joints are what the network produced).
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('e006_compare', ROOT / 'experiments/noise_scale/compare.py')
ns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ns)
e5 = ns._e   # experiments/text_encoder/compare.py (bench, window_rows, boot_diff, ...)
SAVE = ns.SAVE
E005D, E006, E007 = SAVE / 'E005d_qwen4b_xattn', SAVE / 'E006_noise_scale5', SAVE / 'E007_xyz_s5'
SPEC = 'docs/superpowers/specs/2026-12-19-e007-xyz-representation-design.md'
FLOOR = 0.0004   # E006-0 / E007-0: FID of real test motions after the 263-D -> XYZ -> 263-D conversion


def _raw_getter(key):
    """Benchmark metric of the raw joints: raw_<key> for E007, <key> for 263-D runs (their joints are raw)."""
    return lambda m: (m[f'raw_{key}'] if f'raw_{key}' in m else m[key])['values']


METRICS = {**ns.METRICS,
           'raw_slide': ('Foot slide cm/s, raw joints', _raw_getter('slide_cms'), False),
           'raw_jerk': ('Jerk m/s³, raw joints', _raw_getter('jerk'), False),
           'raw_float': ('Floating %, raw joints', _raw_getter('float_pct'), False),
           'raw_bone': ('Bone-length error cm, raw joints', _raw_getter('bone_cm'), False)}
ns.METRICS = e5.METRICS = METRICS
ns.PHYS = ns.PHYS + [('raw_jerk', 'Jerk m/s³ (checks, raw joints)', False),
                     ('raw_slide_cms', 'Foot slide cm/s (checks, raw joints)', False),
                     ('raw_bone_cm', 'Bone-length error cm (checks, raw joints)', False)]
_stock_phys = ns.phys_samples


def phys_samples(run, step, key):
    """raw_<k>: E007's raw joints from scores.json; for 263-D runs the usual value of <k>."""
    if not key.startswith('raw_'):
        return _stock_phys(run, step, key)
    d = run / 'checks' / f's{step:09d}' / 'prompts'
    sc = json.loads((d / 'scores.json').read_text())['samples']
    if key in next(iter(sc.values())):
        out = []
        for n in ('prompts', 'order'):
            sc = json.loads((run / 'checks' / f's{step:09d}' / n / 'scores.json').read_text())['samples']
            out += [sc[k][key] for k in sorted(sc)]
        return np.array(out, dtype=float)
    return _stock_phys(run, step, key[4:])


ns.phys_samples = phys_samples


def window_rows(a, b, steps, w='ema', sampler='cfg2.5'):
    """e5.window_rows, skipping metrics a run does not have (e.g. bone_cm before E006)."""
    get_b = lambda r, s: e5.bench(r, 'val', w, sampler, s)
    if not all(get_b(r, s) for r in (a, b) for s in steps):
        return [], False
    rows = []
    for key, (label, get, hib) in METRICS.items():
        try:
            va = [x for s in steps for x in get(get_b(a, s))]
            vb = [x for s in steps for x in get(get_b(b, s))]
        except KeyError:
            continue
        d, lo, hi = e5.boot_diff(vb, va)
        verdict = '≈' if lo <= 0 <= hi else ('better' if (d > 0) == hib else 'worse')
        rows.append(dict(key=key, label=label, a=np.mean(va), b=np.mean(vb), d=d, lo=lo, hi=hi, verdict=verdict))
    return rows, True


def use(ref, new, ref_label, new_label):
    ns.B, ns.C = ref, new
    ns.LABEL = {'E005b': ref_label, 'E005d': new_label}


def section(ref, ref_label, title, cwin, win_keys=None):
    """Tables for one pair (ref vs E007): checks window, benchmark window, test split."""
    use(ref, E007, ref_label, 'E007 (XYZ, s=5)')
    lines = [f'## {title}', '']
    cs = [s for s in ns.check_steps(E007) if s in set(ns.check_steps(ref))]
    w = [s for s in cwin if s in cs] or cs[-6:]
    crows = ns.check_rows(w) if w else []
    cw = f'{w[0] // 1000}k–{w[-1] // 1000}k' if w else ''
    lines += [f'**Checks {cw}** ({len(w)} checkpoints, paired per sample):', '']
    lines += ns.fmt_check_rows(crows) if crows else ['Pending.']
    win, win_ok = window_rows(ref, E007, ns.WINDOW)
    lines += ['', '**Benchmark, window 170k–200k** (val, EMA, CFG 2.5; 4 checkpoints × 3 reps; E007 after IK, '
                  f'conversion floor FID {FLOOR}):', '']
    if win_ok:
        lines += [l.replace('Δ E006−E005d', f'Δ E007−{ref_label.split()[0]}') for l in ns.fmt_window(win)]
    else:
        lines.append('Pending.')
    tb, tc = e5.bench(ref, 'test', 'ema', 'cfg2.5', 200_000), e5.bench(E007, 'test', 'ema', 'cfg2.5', 200_000)
    if tb and tc:
        lines += ['', '**Test split at 200k** (EMA, 20 reps):', '',
                  f'| Metric | {ref_label} | E007 (XYZ, s=5) | Δ [95% CI] |', '|---|---|---|---|']
        for key, (label, get, _) in METRICS.items():
            try:
                d, lo, hi = e5.boot_diff(get(tc), get(tb))
            except KeyError:
                continue
            lines.append(f'| {label} | {np.mean(get(tb)):.3f} | {np.mean(get(tc)):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |')
    return lines, crows, win, win_ok, w, cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE / 'RESULTS.md')
    ap.add_argument('--brief', action='store_true')
    a = ap.parse_args()
    if not (E007 / 'checks').exists():
        print('no E007 checks yet')
        return
    final_checks = all(s in ns.check_steps(E007) for s in ns.CHECK_WINDOW)
    s6, c6, w6, ok6, cw6, cs6 = section(E006, 'E006 (263-D, s=5)', 'Representation effect: E007 vs E006 (both s = 5)',
                                         ns.CHECK_WINDOW)
    s5, c5, w5, ok5, cw5, cs5 = section(E005D, 'E005d (263-D, s=1)', 'Decision: E007 vs E005d (current default)',
                                         ns.CHECK_WINDOW)
    if a.brief:
        use(E006, E007, 'E006', 'E007')
        print('\n'.join(ns.step_rows(cs6[-4:])).replace('s=1', 'E006').replace('s=5', 'E007'))
        print('\n' + '\n'.join(s6[2:]))
        return
    status = 'final' if (ok5 and ok6 and final_checks) else 'INTERIM (run still going)'
    lines = [f'# E007: absolute XYZ joint positions (s = 5) vs E006 and E005d — {status}', '',
             f'Generated {time.strftime("%Y-%m-%d %H:%M")} by `experiments/xyz_rep/compare.py`; design: `{SPEC}`. '
             'Same text path (Qwen PCA-512 vector + tokens via cross-attention), seed and data order as E006; '
             'the network sees normalised global joint positions (22 × 3) instead of 263-D, with s = 5. '
             'Evaluator numbers (FID, R-precision, MM-Dist, TMR, physics) are of the motion after HumanML3D\'s IK, '
             f'which retargets onto the standard skeleton (conversion floor: FID {FLOOR}); "raw joints" rows are '
             'the network\'s own joints. One seed per run. Checks: 18 + 12 order prompts × seeds 0–9 every 5k, '
             'same noise in all runs.', '', '![E007 vs E006](plots/compare_e006.png)', '']
    lines += s6 + [''] + s5
    lines += ['', '## Predictions (written before the run) and what happened', '']
    if ok6:
        g = {r['key']: r for r in w6}
        v = lambda r: f"{r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] → {r['verdict']}"
        lines += [f"- vs E006: FID lower (target ≤ 0.23; E006 {g['fid']['a']:.3f}): E007 {g['fid']['b']:.3f}, {v(g['fid'])}",
                  f"- vs E006: R@3 about equal: {v(g['r3'])}; TMR about equal: {v(g['tmr'])}",
                  f"- Raw bone-length error > 0 but < 1 cm: E007 {g['raw_bone']['b']:.3f} cm" if 'raw_bone' in g else '- Raw bone-length error: n/a',
                  f"- Jerk about equal to E006: {v(g['jerk'])}",
                  f"- Foot sliding about equal to E006 or worse (main risk): {v(g['slide'])}"]
    else:
        lines.append('- Benchmark predictions: pending (window 170k–200k).')
    if c6:
        lines.append(f"- Checks about equal to E006 (±5 points): prompts {c6[0][3]:+.1%} [{c6[0][4]:+.1%}, {c6[0][5]:+.1%}], "
                     f"order {c6[1][3]:+.1%} [{c6[1][4]:+.1%}, {c6[1][5]:+.1%}]")
    if ok5 and final_checks and c5:
        g = {r['key']: r for r in w5}
        better = g['fid']['hi'] < 0 or g['r3']['lo'] > 0 or g['tmr']['lo'] > 0
        worse_list = [n for n, w in [('FID', g['fid']['lo'] > 0), ('R@3', g['r3']['hi'] < 0), ('TMR', g['tmr']['hi'] < 0),
                                     ('jerk', g['jerk']['lo'] > 0), ('foot sliding', g['slide']['lo'] > 0),
                                     ('prompt checks', c5[0][5] < 0), ('order checks', c5[1][5] < 0),
                                     ('jerk (checks)', c5[4][4] > 0), ('foot sliding (checks)', c5[5][4] > 0)] if w]
        lines.append(f"\n**Decision rule** (vs E005d; adopt XYZ + s=5 only if clearly better on FID, R@3 or TMR beyond the "
                     f"CI and nothing worse beyond its CI, incl. the pooled checks, jerk and foot sliding): "
                     f"**{'adopt XYZ + s=5 (E007)' if better and not worse_list else 'keep E005d'}** "
                     f"(clearly better: {'yes' if better else 'no'}; worse: {', '.join(worse_list) or 'nothing'}).")
    else:
        lines.append('\n**Decision rule:** pending until the 170k–200k window is complete (interim numbers above).')
    use(E006, E007, 'E006', 'E007')
    lines += ['', '## Checks at every 5k step (E007 vs E006; bone = after IK)', '']
    lines += [l.replace('s=1', 'E006').replace('s=5', 'E007') for l in ns.step_rows(cs6)] if cs6 else ['None yet.']
    bs = [s for s in e5.steps_of(E007) if s in set(e5.steps_of(E006))]
    if bs:
        lines += ['', '## Benchmark per checkpoint (val, EMA; E006 = s=1 columns renamed)', '']
        lines += [l.replace('s=1', 'E006').replace('s=5', 'E007') for l in ns.bench_rows(bs)]
    lines += ['', '**Caveats:** one seed per run; TMR shares training data with the evaluator; only 2 of the 12 order '
                  'checks are validated on real motions; E007 is scored after IK (bone lengths forced correct), see the '
                  'raw-joint rows; starting weights differ from E006 in the input/output layers (66 vs 263 wide), which '
                  'also shifts the RNG stream of the other layers; losses are in normalised XYZ units, not comparable.']
    a.out.write_text('\n'.join(lines) + '\n')
    ns.plot(HERE / 'plots/compare_e006.png', cs6, bs)
    print(f'wrote {a.out} ({status}; {len(cs6)} paired check steps vs E006, {len(bs)} benchmark steps)')


if __name__ == '__main__':
    main()
