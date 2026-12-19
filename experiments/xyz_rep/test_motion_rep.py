"""E007 pre-launch checks (spec docs/superpowers/specs/2026-12-19-e007-xyz-representation-design.md, section 4).
Run from baselines/mdm (~2 min):
    .venv/bin/python ../../experiments/xyz_rep/test_motion_rep.py [test_name ...]
Results go to mdm_assets/text_store/gates.json under 'xyz.' (X3 full scale: floor_check.py; X7: check_speed.sh).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'experiments/text_encoder'), str(ROOT / 'experiments/text_tokens'),
                str(ROOT / 'experiments/noise_scale'), str(HERE), '.']
from testlib import run  # noqa: E402
import text_store  # noqa: E402

text_store.install()
import motion_rep  # noqa: E402
from data_loaders.humanml.scripts.motion_process import recover_from_ric  # noqa: E402

DATA = Path('dataset/HumanML3D')
MEAN263, STD263 = np.load(DATA / 'Mean.npy'), np.load(DATA / 'Std.npy')
DEV = 'cuda'


def _clips(split, n, min_len=40, seed=0):
    ids = [l.strip() for l in open(DATA / f'{split}.txt')]
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.permutation(ids):
        p = DATA / 'new_joint_vecs' / f'{i}.npy'
        if p.exists():
            r = np.load(p)
            if len(r) >= min_len and np.isfinite(r).all():
                out.append(r[:196].astype(np.float32))
        if len(out) == n:
            break
    return out


def test_X1_gpu_conversion_matches_numpy():
    """Batched, padded GPU hml_to_xyz == per-clip CPU recover_from_ric on the valid frames."""
    clips = _clips('val', 20)
    T = max(len(c) for c in clips)
    batch = torch.zeros(len(clips), T, 263)
    for i, c in enumerate(clips):
        batch[i, :len(c)] = torch.from_numpy(c)
    xyz = motion_rep.hml_to_xyz(batch.to(DEV)).cpu()
    assert xyz.shape == (len(clips), T, 66), xyz.shape
    err = 0.0
    for i, c in enumerate(clips):
        ref = recover_from_ric(torch.from_numpy(c), 22).reshape(len(c), 66)
        err = max(err, float((xyz[i, :len(c)] - ref).abs().max()))
    assert err < 1e-5, err
    return f'20 val clips, max |GPU - CPU| = {err:.1e} m'


def test_X2_stats():
    """Normalise/denormalise exact; std shared per axis; stats match a recomputation on 10% of train."""
    norm = motion_rep.XyzNorm()
    assert norm.mean.shape == (66,) and norm.std.shape == (66,)
    s = norm.std.view(22, 3)
    assert torch.equal(s, s[:1].expand(22, 3)), 'std must be one value per axis'
    x = torch.randn(4, 50, 66) * 2
    rt = float((norm.denorm(norm.norm(x)) - x).abs().max())
    assert rt < 1e-5, rt
    # independent recomputation over the whole train split: per-clip CPU recover_from_ric, float64 running sums
    ids = [l.strip() for l in open(DATA / 'train.txt')]
    n, s1, s2 = 0, np.zeros(66), np.zeros(66)
    for i in ids:
        x = recover_from_ric(torch.from_numpy(np.load(DATA / 'new_joint_vecs' / f'{i}.npy')).float(), 22)
        x = x.reshape(-1, 66).double().numpy()
        n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + (x ** 2).sum(0)
    m = s1 / n
    var_feat = s2 / n - m ** 2                       # per-feature variance around the per-feature mean
    sd = np.sqrt(var_feat.reshape(22, 3).mean(0) * n / (n - 1))
    dm = float(np.abs(m - norm.mean.double().numpy()).max())
    ds = float((np.abs(sd - s[0].double().numpy()) / sd).max())
    assert dm < 1e-4 and ds < 1e-4, (dm, ds)
    return f'round trip {rt:.1e}; std per axis {[round(float(v), 3) for v in s[0]]} m; ' \
           f'independent full recompute: mean max |Δ| {dm:.1e} m, std max rel Δ {ds:.1e}'


# ---------------------------------------------------------------- Task 2: option, wrapper, guards
from utils.fixseed import fixseed  # noqa: E402
from utils.model_util import create_model_and_diffusion, load_model_wo_clip  # noqa: E402
from utils.sampler_util import ClassifierFreeSampleModel  # noqa: E402
from data_loaders.tensors import collate  # noqa: E402

E006_ARGS = json.loads((ROOT / 'mdm_assets/save/E006_noise_scale5/args.json').read_text())
NO_DATA = SimpleNamespace(dataset=SimpleNamespace())
_CAPS = json.loads((ROOT / 'mdm_assets/text_store/qwen3-emb-4b/tokens/pca512/captions.json').read_text())
TEXTS = [next(c for c in _CAPS if 'sits down' in c), next(c for c in _CAPS if 'kicks' in c and 'right' in c)]


def build(rep='xyz', s=5.0, seed=10):
    fixseed(seed)
    a = {**E006_ARGS, 'noise_scale': s, 'motion_rep': rep}
    if rep is None:
        a.pop('motion_rep')
    return create_model_and_diffusion(SimpleNamespace(**a), NO_DATA)


def _y(lengths=(196, 40)):
    _, kw = collate([{'inp': torch.zeros(263, 1, 196), 'tokens': None, 'lengths': n, 'text': t}
                     for n, t in zip(lengths, TEXTS)])
    return {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in kw['y'].items()}


class Spy(torch.nn.Module):
    """Records the network input and returns a fixed prediction (or a function of the input)."""
    def __init__(self, pred):
        super().__init__()
        self.pred, self.seen = pred, None
        self.anchor = torch.nn.Parameter(torch.zeros(1, device=DEV))  # the sampler reads the device from it
        self.model = SimpleNamespace(rot2xyz=None, pose_rep=None, translation=None, glob=None)

    def forward(self, x, t, y=None):
        self.seen = x.clone()
        return self.pred(x) if callable(self.pred) else self.pred

    def encode_text(self, texts):  # p_sample_loop encodes the captions once before the loop
        return None


def _real_batch(split='test', n=2, lengths=None):
    """Denormalised real clips padded to 196 frames: raw [n, 196, 263] (zeros after each length), lengths."""
    clips = _clips(split, n, min_len=max(lengths) if lengths else 40, seed=3)
    lengths = lengths or [len(c) for c in clips]
    raw = torch.zeros(n, 196, 263)
    for i, (c, l) in enumerate(zip(clips, lengths)):
        raw[i, :l] = torch.from_numpy(c[:l])
    return raw, list(lengths)


def _norm263(raw):
    return (raw - torch.from_numpy(MEAN263)) / torch.from_numpy(STD263)


def _to_mdm(x):  # [B, T, F] -> [B, F, 1, T]
    return x.permute(0, 2, 1).unsqueeze(2).contiguous()


def test_X0_off_is_unchanged():
    """No option and --motion_rep hml: same weights, RNG, no buffer, the noise-scale methods untouched."""
    m0, d0 = build(None); r0 = torch.get_rng_state()
    m1, d1 = build('hml'); r1 = torch.get_rng_state()
    assert torch.equal(r0, r1)
    assert 'motion_rep_xyz' not in dict(m1.named_buffers())
    s0, s1 = m0.state_dict(), m1.state_dict()
    assert s0.keys() == s1.keys() and all(torch.equal(v, s1[k]) for k, v in s0.items())
    assert m1.njoints == 263 and not hasattr(d1, 'motion_rep')
    for f in ('training_losses', 'p_sample_loop', 'ddim_sample_loop'):
        assert 'scale_diffusion' in getattr(d1, f).__qualname__, f   # the E006 wrapper, not ours
    return 'no option == hml: identical weights, RNG, methods; njoints 263'


def test_X4_lengths_and_shapes():
    """Caller shape (B, 263, 1, T) -> (B, 263, 1, T); padding zero; raw joints per sample; loss ignores padding."""
    m, d = build('xyz')
    assert m.njoints == 66 and 'motion_rep_xyz' in dict(m.named_buffers())
    m.to(DEV); m.eval()   # MDM._apply returns None, so .to() cannot be chained
    cfg = ClassifierFreeSampleModel(m).to(DEV).eval()
    y = _y((196, 40)); y['scale'] = torch.full((2,), 2.5, device=DEV)
    d.raw_xyz.clear()
    with torch.no_grad():
        out = d.p_sample_loop(cfg, (2, 263, 1, 196), clip_denoised=False, model_kwargs={'y': y}, progress=False)
    assert out.shape == (2, 263, 1, 196) and out.device.type == 'cuda', out.shape
    assert torch.equal(out[1, :, :, 40:], torch.zeros_like(out[1, :, :, 40:]))
    assert [r.shape for r in d.raw_xyz] == [(196, 22, 3), (40, 22, 3)], [r.shape for r in d.raw_xyz]
    # loss: padded frames (beyond the mask) do not count, whatever they contain
    raw, lens = _real_batch('val', 2, [196, 60])
    x_a = _norm263(raw)
    x_b = x_a.clone(); x_b[1, 60:] = 1e3
    yl = _y((196, 60))
    t = torch.tensor([3, 40], device=DEV)
    eps = torch.randn(2, 66, 1, 196, device=DEV)
    pred = torch.randn(2, 66, 1, 196, device=DEV) * 0.2
    la = d.training_losses(Spy(pred), _to_mdm(x_a).to(DEV), t, model_kwargs={'y': yl}, noise=eps)['loss']
    lb = d.training_losses(Spy(pred), _to_mdm(x_b).to(DEV), t, model_kwargs={'y': yl}, noise=eps)['loss']
    assert torch.allclose(la, lb), (la, lb)
    return f'out {tuple(out.shape)}, padding zero, raw shapes ok, IK failures {d.ik_failures}; loss masked'


def test_X5_composition_with_noise_scale():
    """Network input = sqrt(abar) xyz/5 + sqrt(1-abar) eps; loss = 25 MSE(pred, xyz/5) on valid frames;
    sampling: a model that always predicts z/5 returns process_file(xyz) as normalised 263-D."""
    _, d = build('xyz', 5.0)
    norm = motion_rep.XyzNorm()
    raw, lens = _real_batch('val', 2, [196, 196])
    z = _to_mdm(norm.norm(motion_rep.hml_to_xyz(raw))).to(DEV)          # normalised XYZ [2, 66, 1, 196]
    y = _y((196, 196))
    t = torch.tensor([3, 40], device=DEV)
    eps = torch.randn_like(z)
    pred = torch.randn_like(z) * 0.2
    spy = Spy(pred)
    loss = d.training_losses(spy, _to_mdm(_norm263(raw)).to(DEV), t, model_kwargs={'y': y}, noise=eps)['loss']
    ab = torch.tensor(d.alphas_cumprod, device=DEV, dtype=torch.float32)[t].view(-1, 1, 1, 1)
    want_in = ab.sqrt() * z / 5 + (1 - ab).sqrt() * eps
    err_in = float((spy.seen - want_in).abs().max())
    assert err_in < 1e-4, err_in
    want = 25 * ((pred - z / 5) ** 2).mean(dim=(1, 2, 3))
    assert torch.allclose(loss, want, rtol=1e-4), (loss, want)
    d.raw_xyz.clear()
    with torch.no_grad():
        out = d.p_sample_loop(Spy(lambda x: z / 5), (2, 263, 1, 196), clip_denoised=False,
                              model_kwargs={'y': y}, progress=False)
    want263 = torch.stack([_norm263(torch.from_numpy(motion_rep.xyz_to_hml(
        motion_rep.hml_to_xyz(raw[i]).view(-1, 22, 3).numpy()))) for i in range(2)])
    err = float((out.cpu() - _to_mdm(want263)).abs().max())
    assert err < 1e-3, err
    return f'input exact ({err_in:.1e}), loss = 25 MSE; sample = IK(5 x z/5): max |Δ| {err:.1e}'


def test_X6_guards():
    """Checkpoints do not mix; unsupported sampler options and geometric losses refused."""
    out = []
    mx, mh, mx1 = build('xyz', 5.0)[0], build('hml', 5.0)[0], build('xyz', 1.0)[0]
    for src, dst, name in [(mx, mh, 'xyz -> hml'), (mh, mx, 'hml -> xyz'), (mx, mx1, 'xyz s=5 -> xyz s=1')]:
        try:
            load_model_wo_clip(dst, {k: v.clone() for k, v in src.state_dict().items()})
        except (AssertionError, RuntimeError):
            out.append(f'{name} refused')
            continue
        raise AssertionError(f'{name}: loaded')
    m, d = build('xyz', 1.0)
    shape, y = (2, 263, 1, 196), _y()
    for kw, name in [({}, 'clip_denoised default'), ({'clip_denoised': False, 'dump_steps': [1]}, 'dump_steps'),
                     ({'clip_denoised': False, 'init_image': torch.zeros(shape)}, 'init_image')]:
        try:
            d.p_sample_loop(Spy(torch.zeros(2, 66, 1, 196, device=DEV)), shape, model_kwargs={'y': y}, **kw)
        except AssertionError:
            out.append(f'{name} refused')
            continue
        raise AssertionError(f'{name}: accepted')
    d.lambda_vel = 1.0
    try:
        d.training_losses(Spy(torch.zeros(2, 66, 1, 196, device=DEV)), torch.zeros(2, 263, 1, 196, device=DEV),
                          torch.tensor([0, 0], device=DEV), model_kwargs={'y': y})
    except AssertionError:
        out.append('geometric loss refused (s=1)')
    else:
        raise AssertionError('geometric loss accepted')
    return '; '.join(out)


def test_X3lite_roundtrip_via_wrapper():
    """32 real test clips through the wrapper's output path == roundtrip_check.roundtrip (E006-0)."""
    import roundtrip_check as rc
    rc.setup_process_file()
    _, d = build('xyz', 1.0)
    norm = motion_rep.XyzNorm()
    clips = _clips('test', 32, seed=5)
    worst = 0.0
    for k in range(0, 32, 16):
        part = clips[k:k + 16]
        raw = torch.zeros(len(part), 196, 263)
        for i, c in enumerate(part):
            raw[i, :len(c)] = torch.from_numpy(c)
        lens = [len(c) for c in part]
        z = _to_mdm(norm.norm(motion_rep.hml_to_xyz(raw))).to(DEV)
        out = d.decode(z, lens).cpu()
        for i, c in enumerate(part):
            want = _norm263(torch.from_numpy(rc.roundtrip(c)))
            worst = max(worst, float((out[i, :, 0, :len(c)].T - want).abs().max()))
    assert worst < 1e-3, worst
    return f'32 test clips, max |wrapper - roundtrip| = {worst:.1e} (normalised units)'


def test_ik_failure_does_not_crash():
    """Non-finite or degenerate XYZ -> that sample comes back as zeros and is counted; others unaffected."""
    _, d = build('xyz', 1.0)
    norm = motion_rep.XyzNorm()
    raw, _ = _real_batch('val', 1, [120])
    good = norm.norm(motion_rep.hml_to_xyz(raw))[0]
    z = torch.stack([good, torch.full_like(good, float('nan')), norm.norm(torch.zeros_like(good))])
    before = d.ik_failures
    out = d.decode(_to_mdm(z).to(DEV), [120, 120, 120]).cpu()
    assert d.ik_failures - before == 2, d.ik_failures - before
    assert torch.equal(out[1], torch.zeros_like(out[1])) and torch.equal(out[2], torch.zeros_like(out[2]))
    assert out[0, :, :, :120].abs().sum() > 0
    return 'NaN and all-zero joints -> zeros, 2 failures counted; good sample intact'


def test_X4b_fixed_263_noise_accepted():
    """val_loss.py passes fixed noise shaped like the 263-D motion: its first 66 channels are used."""
    _, d = build('xyz', 5.0)
    raw, _ = _real_batch('val', 2, [196, 196])
    x = _to_mdm(_norm263(raw)).to(DEV)
    y = _y((196, 196))
    t = torch.tensor([3, 40], device=DEV)
    n263 = torch.randn(2, 263, 1, 196, device=DEV)
    pred = torch.randn(2, 66, 1, 196, device=DEV) * 0.2
    a = d.training_losses(Spy(pred), x, t, model_kwargs={'y': y}, noise=n263)['loss']
    b = d.training_losses(Spy(pred), x, t, model_kwargs={'y': y}, noise=n263[:, :66].contiguous())['loss']
    assert torch.equal(a, b), (a, b)
    return '263-channel noise -> first 66 channels, identical loss'


def test_pool_safe_with_unguarded_main():
    """IK workers must not re-run the caller's main script (eval_tier0.py parses required args at import)."""
    import subprocess
    import tempfile
    script = f'''
import argparse, sys
p = argparse.ArgumentParser(); p.add_argument('--name', required=True); a, _ = p.parse_known_args()
sys.path[:0] = {[str(ROOT / 'experiments/text_encoder'), str(ROOT / 'experiments/text_tokens'),
                 str(ROOT / 'experiments/noise_scale'), str(HERE), '.']!r}
import torch, motion_rep
from types import SimpleNamespace
d = motion_rep.xyz_diffusion(SimpleNamespace(training_losses=None, p_sample_loop=None, ddim_sample_loop=None))
xn = torch.zeros(4, 66, 1, 60)
out = d.decode(xn, [60] * 4)
print('OK', tuple(out.shape), d.ik_failures)
'''
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(script)
    r = subprocess.run([sys.executable, f.name, '--name', 'x'], capture_output=True, text=True, timeout=300,
                       env={**__import__('os').environ, 'E007_IK_WORKERS': '4'})
    assert r.returncode == 0 and 'OK' in r.stdout, r.stderr[-800:]
    return r.stdout.strip()


# ---------------------------------------------------------------- Task 3: raw-XYZ physics
def test_X3b_raw_metrics_only_for_xyz():
    """raw_* physics: computed from diffusion.raw_xyz when present (benchmark, checks), aggregated by run_checks,
    logged by watch; 263-D runs never get raw_* keys."""
    import tempfile
    sys.path[:0] = [str(ROOT / 'experiments/tier0'), str(ROOT / 'experiments/visualize'), str(ROOT / 'scripts')]
    import scoring
    import run_checks
    raw, lens = _real_batch('val', 3)
    joints = [motion_rep.hml_to_xyz(raw[i, :lens[i]]).view(-1, 22, 3).numpy() for i in range(3)]
    r = scoring.raw_physics(joints)
    assert set(r) == {f'raw_{k}' for k in scoring.PHYS_KEYS} | {'ik_failures'}, set(r)
    assert r['raw_bone_cm'] < 0.01, r          # real motions: correct bones
    # hooks are guarded by the diffusion attribute (263-D diffusions have none)
    src_eval = (ROOT / 'experiments/tier0/eval_tier0.py').read_text()
    src_samp = (ROOT / 'experiments/visualize/sample_checkpoints.py').read_text()
    src_watch = (ROOT / 'experiments/baseline/watch.py').read_text()
    assert "getattr(diffusion, 'raw_xyz', None)" in src_eval and 'raw_physics(' in src_eval
    assert "getattr(diffusion, 'raw_xyz', None)" in src_samp and "f'raw_{k}'" in src_samp
    assert "startswith('raw_')" in src_watch
    _, dh = build('hml')
    assert getattr(dh, 'raw_xyz', None) is None
    # run_checks aggregates raw_* keys when present, and only then
    with tempfile.TemporaryDirectory() as tmp:
        for with_raw in (True, False):
            for name in ('prompts', 'order'):
                d = Path(tmp) / str(with_raw) / name
                d.mkdir(parents=True)
                v = dict(jerk=50.0, slide_cms=7.0, float_pct=5.0, bone_cm=0.1)
                if with_raw:
                    v.update(raw_jerk=60.0, raw_slide_cms=8.0, raw_float_pct=6.0, raw_bone_cm=1.5)
                (d / 'scores.json').write_text(json.dumps({'samples': {'0/0/a': v}}))
        p1, p0 = run_checks.physics(Path(tmp) / 'True'), run_checks.physics(Path(tmp) / 'False')
    assert p1['raw_bone_cm'] == 1.5 and p1['bone_cm'] == 0.1, p1
    assert not any(k.startswith('raw_') for k in p0), p0
    return f'raw physics of 3 real clips: bone {r["raw_bone_cm"]:.4f} cm, jerk {r["raw_jerk"]:.0f}; hooks guarded; ' \
           f'run_checks aggregates raw_* only when present'


if __name__ == '__main__':
    run(globals(), 'xyz')
