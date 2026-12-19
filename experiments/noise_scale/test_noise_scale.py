"""E006 pre-launch checks. Run from baselines/mdm (~1 min):
    .venv/bin/python ../../experiments/noise_scale/test_noise_scale.py [test_name ...]
Results go to mdm_assets/text_store/gates.json under 'noise.' (N7, 200-step training and speed: check_speed.sh).
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'experiments/text_encoder'), str(ROOT / 'experiments/text_tokens'), str(HERE), '.']
from testlib import run  # noqa: E402
import text_store  # noqa: E402

text_store.install()
import noise_scale  # noqa: E402
from utils.fixseed import fixseed  # noqa: E402
from utils.model_util import create_model_and_diffusion, load_model_wo_clip  # noqa: E402
from utils.sampler_util import ClassifierFreeSampleModel  # noqa: E402
from data_loaders.tensors import collate  # noqa: E402

S = ROOT / 'mdm_assets/text_store/qwen3-emb-4b'
E005D_ARGS = json.loads((ROOT / 'mdm_assets/save/E005d_qwen4b_xattn/args.json').read_text())
NO_DATA = SimpleNamespace(dataset=SimpleNamespace())
DEV = 'cuda'
_CAPS = json.loads((S / 'tokens/pca512/captions.json').read_text())
TEXTS = [next(c for c in _CAPS if 'sits down' in c), next(c for c in _CAPS if 'kicks' in c and 'right' in c)]


def build(s=1.0, seed=10):
    fixseed(seed)
    a = {**E005D_ARGS, 'noise_scale': s}
    if s is None:
        a.pop('noise_scale')
    return create_model_and_diffusion(SimpleNamespace(**a), NO_DATA)


def _batch(n_frames=(196, 120)):
    _, kw = collate([{'inp': torch.zeros(263, 1, 196), 'tokens': None, 'lengths': n, 'text': t}
                     for n, t in zip(n_frames, TEXTS)])
    return {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in kw['y'].items()}


def test_N0_off_is_unchanged():
    """--noise_scale 1 (and no option, as in E005d's args.json): same weights, same RNG, no buffer, stock methods."""
    out = []
    for s in (None, 1.0):
        m0, d0 = build(None); r0 = torch.get_rng_state()
        m1, d1 = build(s); r1 = torch.get_rng_state()
        assert torch.equal(r0, r1)
        assert 'noise_scale' not in dict(m1.named_buffers())
        assert m0.state_dict().keys() == m1.state_dict().keys()
        assert all(torch.equal(v, m1.state_dict()[k]) for k, v in m0.state_dict().items())
        for f in ('training_losses', 'p_sample_loop', 'ddim_sample_loop'):
            assert f not in vars(d1), f'{f} wrapped at s={s}'
        out.append(f's={s}: identical')
    return '; '.join(out) + ' (weights, RNG, methods)'


def test_N1_shared_init_and_rng():
    """s=5 changes no weight and no random stream (same init, same data order as E005d)."""
    m0, _ = build(1.0); r0 = torch.get_rng_state()
    m5, d5 = build(5.0); r5 = torch.get_rng_state()
    assert torch.equal(r0, r5)
    s0, s5 = m0.state_dict(), m5.state_dict()
    assert set(s5) - set(s0) == {'noise_scale'} and float(s5['noise_scale']) == 5.0
    assert all(torch.equal(v, s5[k]) for k, v in s0.items())
    assert d5.noise_scale == 5.0
    return f'{len(s0)} tensors identical, + buffer noise_scale=5; RNG identical'


class Spy(torch.nn.Module):
    """Records the network input and returns a fixed 'prediction'."""
    def __init__(self, pred):
        super().__init__()
        self.pred, self.seen = pred, None
        self.model = SimpleNamespace(rot2xyz=None, pose_rep=None, translation=None, glob=None)

    def forward(self, x, t, y=None):
        self.seen = x.clone()
        return self.pred


def test_N2_training_math():
    """x_t = sqrt(abar) x0/s + sqrt(1-abar) eps is what the network sees; loss = s^2 * MSE(pred, x0/s), i.e. the
    data-space x0 MSE of the rescaled prediction; s=1 is the stock loss."""
    torch.manual_seed(0)
    x0 = torch.randn(2, 263, 1, 196, device=DEV) * 1.3 + 0.2
    eps = torch.randn_like(x0)
    pred = torch.randn_like(x0) * 0.3
    t = torch.tensor([3, 40], device=DEV)
    y = {'mask': torch.ones(2, 1, 1, 196, dtype=torch.bool, device=DEV)}
    _, d1 = build(1.0); _, d5 = build(5.0)
    spy1, spy5 = Spy(pred), Spy(pred)
    l1 = d1.training_losses(spy1, x0, t, model_kwargs={'y': y}, noise=eps)['loss']
    l5 = d5.training_losses(spy5, x0, t, model_kwargs={'y': y}, noise=eps)['loss']
    ab = torch.tensor(d5.alphas_cumprod, device=DEV, dtype=torch.float32)[t].view(-1, 1, 1, 1)
    want_in = ab.sqrt() * x0 / 5 + (1 - ab).sqrt() * eps
    assert torch.allclose(spy5.seen, want_in, atol=1e-5), (spy5.seen - want_in).abs().max()
    want5 = 25 * ((pred - x0 / 5) ** 2).mean(dim=(1, 2, 3))
    want1 = ((pred - x0) ** 2).mean(dim=(1, 2, 3))
    assert torch.allclose(l5, want5, rtol=1e-4) and torch.allclose(l1, want1, rtol=1e-4), (l5, want5, l1, want1)
    # data-space view: the scaled run's prediction 5*pred has data-space error 5*pred - x0, and 25*mse(pred, x0/5) = mse(5*pred, x0)
    assert torch.allclose(l5, ((5 * pred - x0) ** 2).mean(dim=(1, 2, 3)), rtol=1e-4)
    snr1 = ab / (1 - ab); snr5 = snr1 / 25
    return (f'input and loss exact; SNR at t=3: {snr1[0].item():.2f} -> {snr5[0].item():.2f}, '
            f't=40: {snr1[1].item():.3g} -> {snr5[1].item():.3g} (log-SNR shift {-2 * math.log(5):.2f})')


def test_N3_sampling_scales_back():
    """s=5 sampling = the stock 50-step loop in scaled space, result times 5; clip_denoised=True is refused."""
    m, d5 = build(5.0)
    _, d1 = build(1.0)
    m.to(DEV); m.eval()
    cfg = ClassifierFreeSampleModel(m).to(DEV).eval()
    y = _batch(); y['scale'] = torch.full((2,), 2.5, device=DEV)
    shape = (2, 263, 1, 196)
    with torch.no_grad():
        torch.manual_seed(1); a = d5.p_sample_loop(cfg, shape, clip_denoised=False, model_kwargs={'y': dict(y)})
        torch.manual_seed(1); b = d1.p_sample_loop(cfg, shape, clip_denoised=False, model_kwargs={'y': dict(y)})
        torch.manual_seed(1); c = d5.p_sample_loop(cfg, shape, clip_denoised=False, model_kwargs={'y': dict(y)},
                                                   dump_steps=[0, 49])
    assert torch.equal(a, 5 * b), (a - 5 * b).abs().max()
    assert isinstance(c, list) and torch.equal(c[-1], a)
    try:
        d5.p_sample_loop(cfg, shape, model_kwargs={'y': dict(y)})
    except AssertionError:
        return 'sample = 5 x stock loop (bit-identical); dump_steps scaled; default clip_denoised=True refused'
    raise AssertionError('clip_denoised=True was accepted')


def test_N4_geometric_losses_refused():
    """MDM's geometric losses would see scaled motion: refused with s != 1."""
    _, d5 = build(5.0)
    d5.lambda_vel = 1.0
    try:
        d5.training_losses(Spy(torch.zeros(1, 263, 1, 8, device=DEV)), torch.zeros(1, 263, 1, 8, device=DEV),
                           torch.tensor([0], device=DEV),
                           model_kwargs={'y': {'mask': torch.ones(1, 1, 1, 8, dtype=torch.bool, device=DEV)}})
    except AssertionError:
        return 'refused'
    raise AssertionError('accepted')


def test_N5_checkpoints_do_not_mix():
    m1, m3, m5, m5b = build(1.0)[0], build(3.0)[0], build(5.0)[0], build(5.0)[0]
    out = []
    for src, dst, name in [(m5, m1, 's=5 ckpt -> s=1 model'), (m1, m5, 's=1 ckpt -> s=5 model'),
                           (m3, m5, 's=3 ckpt -> s=5 model')]:
        try:
            load_model_wo_clip(dst, {k: v.clone() for k, v in src.state_dict().items()})
        except (AssertionError, RuntimeError):
            out.append(f'{name}: refused')
            continue
        raise AssertionError(f'{name}: loaded')
    load_model_wo_clip(m5b, {k: v.clone() for k, v in m5.state_dict().items()})
    return '; '.join(out) + '; s=5 -> s=5 loads'


def test_N6_entry_scripts_pass_clip_false():
    """Every sampler call in the eval path passes clip_denoised=False (the wrapper requires it)."""
    files = {'MDM eval loader': ROOT / 'baselines/mdm/data_loaders/humanml/motion_loaders/comp_v6_model_dataset.py',
             'checks': ROOT / 'experiments/visualize/sample_checkpoints.py',
             'best-of-N': ROOT / 'experiments/tier0/guidance.py'}
    src = {k: p.read_text() for k, p in files.items()}
    assert 'clip_denoised = False' in src['MDM eval loader'] and 'clip_denoised=clip_denoised' in src['MDM eval loader']
    assert 'clip_denoised=False' in src['checks']
    assert '**kw' in src['best-of-N']   # passes the caller's clip_denoised through
    return 'eval loader, prompt/order checks: clip_denoised=False; best-of-N forwards it'


if __name__ == '__main__':
    run(globals(), 'noise')
