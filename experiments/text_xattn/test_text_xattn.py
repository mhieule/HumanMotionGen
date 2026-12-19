"""E005d pre-launch checks (spec section 3). Run from baselines/mdm (~1 min):
    .venv/bin/python ../../experiments/text_xattn/test_text_xattn.py [test_name ...]
Results go to mdm_assets/text_store/gates.json under 'xattn.' (X7, 200-step training and speed: check_speed.sh).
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
sys.path[:0] = [str(ROOT / 'experiments/text_encoder'), str(ROOT / 'experiments/text_tokens'), str(HERE), '.']
from testlib import run  # noqa: E402
import text_store  # noqa: E402

text_store.install()
import text_xattn  # noqa: E402
from utils.fixseed import fixseed  # noqa: E402
from utils.model_util import create_model_and_diffusion, load_model_wo_clip  # noqa: E402

S = ROOT / 'mdm_assets/text_store/qwen3-emb-4b'
E005B_ARGS = json.loads((ROOT / 'mdm_assets/save/E005b_qwen4b_tokens/args.json').read_text())
NO_DATA = SimpleNamespace(dataset=SimpleNamespace())
DEV = 'cuda'
_CAPS = json.loads((S / 'tokens/pca512/captions.json').read_text())
_N = np.diff(np.load(S / 'tokens/pca512/offsets.npy'))
SHORT = _CAPS[int(np.argmin(np.where(_N >= 6, _N, 999)))]
LONG = _CAPS[int(np.argmax(np.where(_N <= 40, _N, 0)))]
SIT = next(c for c in _CAPS if 'sits down' in c and 'stands up' in c)
KICK = next(c for c in _CAPS if 'kicks' in c and 'right' in c)
SKIP = ('text_store_sha', 'text_tokens_sha')


def build(xattn=True, seed=10):
    fixseed(seed)
    a = {**E005B_ARGS, 'text_store': str(S / 'pca512'), 'text_tokens': str(S / 'tokens/pca512'),
         'text_proj': '', 'text_xattn': xattn}
    return create_model_and_diffusion(SimpleNamespace(**a), NO_DATA)[0]


def _ready(m):
    m.to(DEV)
    m.eval()
    return m


def _inputs(texts, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(texts), 263, 1, 196, generator=g).to(DEV)
    return x, torch.full((len(texts),), 25, device=DEV), torch.ones(len(texts), 1, 1, 196, device=DEV)


def test_X0_layer_loop_equals_encoder():
    """The hand-written layer loop (without cross-attention) computes nn.TransformerEncoder exactly."""
    m = build(True); m.to(DEV)
    h = torch.randn(197, 3, 512, device=DEV)
    km = torch.zeros(3, 197, dtype=torch.bool, device=DEV)
    km[1, 150:] = True
    out = {}
    for mode in ('eval', 'train'):
        getattr(m, mode)()
        with torch.no_grad():
            torch.manual_seed(0); a = m.seqTransEncoder(h, src_key_padding_mask=km)
            torch.manual_seed(0); b = text_xattn.encoder_loop(m, h, km)
        out[mode] = (a - b)[:, [0, 2]].abs().max().item()   # rows with padding: the eval fast path zeroes padded outputs
        out[mode + '_valid1'] = (a - b)[:150, 1].abs().max().item()
    assert max(out.values()) < 1e-4, out
    return 'max diff ' + ', '.join(f'{k} {v:.1e}' for k, v in out.items()) + ' (train: same dropout draws)'


def test_X1_shared_init_and_rng():
    """Every E005b weight starts identical, the global RNG after creation is identical (same data order)."""
    m0 = build(False); r0 = torch.get_rng_state()
    m1 = build(True); r1 = torch.get_rng_state()
    s0 = {k: v for k, v in m0.state_dict().items() if k not in SKIP}
    s1 = {k: v for k, v in m1.state_dict().items() if k not in SKIP}
    new = sorted(set(s1) - set(s0))
    assert set(s0) <= set(s1) and all(k.startswith('text_xattn_blocks.') for k in new), new
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k
    assert torch.equal(r0, r1), 'global RNG state differs after model creation'
    n_new = sum(p.numel() for p in m1.text_xattn_blocks.parameters())
    n_all = sum(p.numel() for p in m0.parameters())
    return (f'{len(s0)} E005b tensors identical, RNG identical; {len(new)} new tensors in 8 cross-attention blocks: '
            f'{n_new:,} params (+{n_new / n_all:.1%} on {n_all:,})')


def test_X2_uncond_ignores_text_and_equals_e005b():
    """Unconditional: the caption has no effect; at init it is E005b's unconditional output (the extra
    LayerNorm of an already normalised vector is the identity up to eps)."""
    m0, m1 = _ready(build(False)), _ready(build(True))
    x, t, mask = _inputs([SIT, KICK])
    with torch.no_grad():
        ua = m1(x[:1], t[:1], {'text': [SIT], 'uncond': True, 'mask': mask[:1]})
        ub = m1(x[:1], t[:1], {'text': [KICK], 'uncond': True, 'mask': mask[:1]})
        u0 = m0(x[:1], t[:1], {'text': [SIT], 'uncond': True, 'mask': mask[:1]})
    assert torch.isfinite(ua).all()
    d_unc, d_b = (ua - ub).abs().max().item(), (ua - u0).abs().max().item()
    assert d_unc < 1e-5 and d_b < 1e-3, (d_unc, d_b)
    return f'uncond ignores the caption ({d_unc:.1e}); equals E005b uncond at init ({d_b:.1e}, mean |out| {u0.abs().mean():.2f})'


def test_X3_padding_invariant_and_mixed_batch():
    """A caption's output does not depend on the other captions in the batch (padding, dropped neighbours)."""
    m = _ready(build(True))
    x, t, mask = _inputs([SHORT, LONG])
    with torch.no_grad():
        alone = m(x[:1], t[:1], {'text': [SHORT], 'mask': mask[:1]})
        batch = m(x, t, {'text': [SHORT, LONG], 'mask': mask})
        # training-style batch: LONG's text dropped by the CFG coin, SHORT kept
        enc = m.encode_text([SHORT, LONG]); enc[:, 1] = 0
        mixed = m(x, t, {'text': [SHORT, LONG], 'mask': mask, 'text_embed': enc})
        unc = m(x[1:], t[1:], {'text': [LONG], 'mask': mask[1:], 'uncond': True})
    d_pad = (alone - batch[:1]).abs().max().item()
    d_mix = max((alone - mixed[:1]).abs().max().item(), (unc - mixed[1:]).abs().max().item())
    assert d_pad < 1e-4 and d_mix < 1e-4, (d_pad, d_mix)
    return f'padding invariant ({d_pad:.1e}); kept/dropped samples in one batch independent ({d_mix:.1e})'


def test_X4_text_reaches_output_through_xattn():
    """Gradients reach every cross-attention block and E005b's token layers; the word tokens change the output."""
    m = build(True); m.to(DEV); m.train()
    texts = [SHORT, LONG, SIT, KICK]
    x, t, mask = _inputs(texts)
    m(x, t, {'text': texts, 'mask': mask}).pow(2).mean().backward()
    g = [b.attn.in_proj_weight.grad.norm().item() for b in m.text_xattn_blocks]
    gt = m.embed_text_tokens.weight.grad.norm().item()
    assert min(g) > 0 and gt > 0, (g, gt)
    m.eval()
    with torch.no_grad():   # same pooled vector, word tokens of another caption -> output changes
        enc = m.encode_text([SIT])
        a = m(x[:1], t[:1], {'text': [SIT], 'mask': mask[:1], 'text_embed': enc})
        b = m(x[:1], t[:1], {'text': [KICK], 'mask': mask[:1], 'text_embed': enc})
    d = (a - b).abs().mean().item()
    assert d > 1e-3, d
    return f'grad norms in_proj per block {min(g):.1e}..{max(g):.1e}, embed_text_tokens {gt:.1e}; swapping only the word tokens changes the output by {d:.3f} (mean abs)'


def test_X5_checkpoints_do_not_mix():
    m0, m1 = build(False), build(True)
    out = []
    for src, dst, name in [(m1, m0, 'E005d ckpt -> E005b model'), (m0, m1, 'E005b ckpt -> E005d model')]:
        sd = {k: v.clone() for k, v in src.state_dict().items()}
        try:
            load_model_wo_clip(dst, sd)
        except (AssertionError, RuntimeError):
            out.append(f'{name}: refused')
            continue
        raise AssertionError(f'{name}: loaded')
    return '; '.join(out)


def test_X6_off_is_unchanged():
    """--text_xattn off: E005b's model and output are exactly what they were (no new tensors, same forward)."""
    m = _ready(build(False))
    assert not hasattr(m, 'text_xattn_blocks') and not getattr(m, 'text_xattn', False)
    sys.path.insert(0, str(ROOT / 'experiments/text_tokens'))
    import text_tokens
    x, t, mask = _inputs([SIT, KICK])
    y = {'text': [SIT, KICK], 'mask': mask}
    with torch.no_grad():
        a = m(x, t, dict(y)); b = text_tokens._forward(m, x, t, dict(y))
    assert torch.equal(a, b)
    return 'off: no new tensors, forward is E005b\'s _forward (bit-identical)'


if __name__ == '__main__':
    run(globals(), 'xattn')
