"""E005c pre-launch checks (spec section 3). Run from baselines/mdm (~2 min):
    .venv/bin/python ../../experiments/text_proj/test_text_proj.py [test_name ...]
Results go to mdm_assets/text_store/gates.json under 'proj.' (P7, the 200-step training comparison and
speed: check_equivalence.sh).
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
from build_store import split_captions  # noqa: E402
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


def build(learned=True, seed=10):
    fixseed(seed)
    a = {**E005B_ARGS, 'text_store': str(S / 'pca512'), 'text_tokens': str(S / 'tokens/pca512'), 'text_proj': ''}
    if learned:
        a.update(text_store=str(S / 'raw'), text_tokens=str(S / 'tokens/raw'), text_proj='learned')
    return create_model_and_diffusion(SimpleNamespace(**a), NO_DATA)[0]


def _ready(m):
    m.to(DEV)
    m.eval()
    return m


def _inputs(texts, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(texts), 263, 1, 196, generator=g).to(DEV)
    return x, torch.full((len(texts),), 25, device=DEV), torch.ones(len(texts), 1, 1, 196, device=DEV)


def test_P1_shared_init_and_rng():
    """Every E005b weight starts identical, the global RNG after creation is identical (same data order)."""
    m0 = build(False); r0 = torch.get_rng_state()
    m1 = build(True); r1 = torch.get_rng_state()
    s0 = {k: v for k, v in m0.state_dict().items() if k not in SKIP}
    s1 = {k: v for k, v in m1.state_dict().items() if k not in SKIP}
    new = sorted(set(s1) - set(s0))
    assert set(s0) <= set(s1) and new == ['proj_text.weight', 'proj_tokens.weight'], new
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k
    assert torch.equal(r0, r1), 'global RNG state differs after model creation'
    n_new = sum(s1[k].numel() for k in new)
    n_all = sum(p.numel() for p in m0.parameters())
    return f'{len(s0)} E005b tensors identical, RNG identical; new {new}: {n_new:,} params (+{n_new / n_all:.1%})'


def test_P2_step0_equals_e005b():
    """At step 0, E005c computes E005b's function (E005b stored its token features as float16)."""
    m0, m1 = _ready(build(False)), _ready(build(True))
    texts = [SHORT, LONG, SIT, KICK]
    with torch.no_grad():
        p0, p1 = m0.encode_text(texts), m1.encode_text(texts)
        d_pool = ((p0 - p1).norm(dim=-1) / p0.norm(dim=-1)).max().item()
        x, t, mask = _inputs(texts)
        out = {}
        for unc in (False, True):
            y = {'text': texts, 'mask': mask, 'uncond': unc}
            o0, o1 = m0(x, t, dict(y)), m1(x, t, dict(y))
            out[unc] = ((o0 - o1).abs().max().item(), o0.abs().mean().item())
    assert d_pool < 1e-4, d_pool
    assert out[True][0] < 1e-5, out[True]                       # uncond: no text at all, must be identical
    assert out[False][0] < 1e-3, out[False]                    # only float16 rounding of E005b's token store
    return (f'pooled vector rel diff {d_pool:.1e}; output max diff cond {out[False][0]:.1e} '
            f'(mean |output| {out[False][1]:.2f}), uncond {out[True][0]:.1e}')


def test_P3_gradients_reach_projections():
    m = build(True); m.to(DEV); m.train()
    texts = [SHORT, LONG, SIT, KICK]
    x, t, mask = _inputs(texts)
    m(x, t, {'text': texts, 'mask': mask}).pow(2).mean().backward()
    g1, g2 = m.proj_text.weight.grad, m.proj_tokens.weight.grad
    assert g1 is not None and g2 is not None and g1.abs().sum() > 0 and g2.abs().sum() > 0
    opt_names = {n for n, p in m.named_parameters() if p.requires_grad}
    assert {'proj_text.weight', 'proj_tokens.weight'} <= opt_names
    return f'grad norms: proj_text {g1.norm():.2e}, proj_tokens {g2.norm():.2e}; both trainable'


def test_P4_uncond_and_padding():
    m = _ready(build(True))
    x, t, mask = _inputs([SIT, KICK])
    with torch.no_grad():
        ua = m(x[:1], t[:1], {'text': [SIT], 'uncond': True, 'mask': mask[:1]})
        ub = m(x[:1], t[:1], {'text': [KICK], 'uncond': True, 'mask': mask[:1]})
        x2, t2, mask2 = _inputs([SHORT, LONG])
        alone = m(x2[:1], t2[:1], {'text': [SHORT], 'mask': mask2[:1]})
        batch = m(x2, t2, {'text': [SHORT, LONG], 'mask': mask2})
    d_unc, d_pad = (ua - ub).abs().max().item(), (alone - batch[:1]).abs().max().item()
    assert d_unc < 1e-5 and d_pad < 1e-4, (d_unc, d_pad)
    return f'uncond ignores the caption ({d_unc:.1e}); padding invariant ({d_pad:.1e})'


def test_P5_checkpoints_do_not_mix():
    m0, m1 = build(False), build(True)
    out = []
    for src, dst, name in [(m1, m0, 'E005c ckpt -> E005b model'), (m0, m1, 'E005b ckpt -> E005c model')]:
        sd = {k: v.clone() for k, v in src.state_dict().items()}
        try:
            load_model_wo_clip(dst, sd)
        except (AssertionError, RuntimeError):
            out.append(f'{name}: refused')
            continue
        raise AssertionError(f'{name}: loaded')
    return '; '.join(out)


def test_P6_raw_stores_cover_everything():
    caps_pool = json.loads((S / 'raw/captions.json').read_text())
    caps_tok = json.loads((S / 'tokens/raw/captions.json').read_text())
    assert caps_pool == caps_tok == _CAPS
    for split in ['train', 'val', 'test']:
        assert not (split_captions(split) - set(caps_pool)), split
    extras = [json.loads((S / d / 'extra_captions.json').read_text()) for d in ('raw', 'tokens/raw', 'pca512', 'tokens/pca512')]
    assert all(e == extras[0] for e in extras), 'extra captions differ between stores'
    prompts = [p['text'] for f in ('experiments/visualize/prompts.json', 'experiments/text_tokens/order_prompts.json')
               for p in json.loads((ROOT / f).read_text())['prompts']]
    assert set(prompts) <= set(caps_pool) | set(extras[0])
    return f'{len(caps_pool):,} captions + {len(extras[0])} extras in all four stores; all 30 check prompts covered'


if __name__ == '__main__':
    run(globals(), 'proj')
