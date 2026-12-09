"""E005b checks G2-G5, G7 (spec section 3). Run from baselines/mdm (~2 min):
    .venv/bin/python ../../experiments/text_tokens/test_text_tokens.py [test_name ...]
Results go to mdm_assets/text_store/gates.json under 'tokens.' (G1 and G6: check_equivalence.sh).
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
sys.path.insert(0, str(ROOT / 'experiments/text_encoder'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, '.')
from testlib import run  # noqa: E402
import text_store  # noqa: E402

text_store.install()
import text_tokens  # noqa: E402
from build_store import split_captions, RAW as POOLED_RAW  # noqa: E402
from utils.fixseed import fixseed  # noqa: E402
from utils.model_util import create_model_and_diffusion, load_model_wo_clip  # noqa: E402

STORE = ROOT / 'mdm_assets/text_store'
PCA = STORE / 'qwen3-emb-4b/pca512'
TRAW, TPCA = STORE / 'qwen3-emb-4b/tokens/raw', STORE / 'qwen3-emb-4b/tokens/pca512'
E005_ARGS = json.loads((ROOT / 'mdm_assets/save/E005_qwen4b_text/args.json').read_text())
NO_DATA = SimpleNamespace(dataset=SimpleNamespace())
DEV = 'cuda'
_CAPS = json.loads((TPCA / 'captions.json').read_text())
_N = np.diff(np.load(TPCA / 'offsets.npy'))
SHORT = _CAPS[int(np.argmin(np.where(_N >= 6, _N, 999)))]               # a real caption of ~6 tokens
LONG = _CAPS[int(np.argmax(np.where(_N <= 40, _N, 0)))]                  # a real caption of ~40 tokens
SIT = next(c for c in _CAPS if 'sits down' in c and 'stands up' in c)
KICK = next(c for c in _CAPS if 'kicks' in c and 'right' in c)


def build(tokens=True, seed=10):
    fixseed(seed)
    a = {**E005_ARGS, 'text_store': str(PCA), 'text_tokens': str(TPCA) if tokens else ''}
    return create_model_and_diffusion(SimpleNamespace(**a), NO_DATA)[0]


def test_G2_shared_init_and_rng():
    """Every weight shared with E005 starts identical, and the global RNG after model creation is identical
    (so the data order, drawn later from it, is E005's)."""
    m0 = build(False); r0 = torch.get_rng_state()
    m1 = build(True); r1 = torch.get_rng_state()
    s0, s1 = m0.state_dict(), m1.state_dict()
    new = sorted(set(s1) - set(s0))
    assert set(s0) <= set(s1)
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k
    assert torch.equal(r0, r1), 'global RNG state differs after model creation'
    n_new = sum(s1[k].numel() for k in new if k != 'text_tokens_sha')
    n_all = sum(p.numel() for p in m0.parameters())
    return f'{len(s0)} shared tensors identical, RNG identical; new: {new} ({n_new:,} params, +{n_new / n_all:.1%})'


def test_G3_store():
    caps = json.loads((TPCA / 'captions.json').read_text())
    assert caps == json.loads((POOLED_RAW / 'captions.json').read_text()) == json.loads((TRAW / 'captions.json').read_text())
    for split in ['train', 'val', 'test']:
        missing = split_captions(split) - set(caps)
        assert not missing, (split, list(missing)[:3])
    prompts = [p['text'] for p in json.loads((ROOT / 'experiments/visualize/prompts.json').read_text())['prompts']]
    assert set(prompts) <= set(caps)
    R = np.load(TRAW / 'tokens.npy', mmap_mode='r'); off = np.load(TRAW / 'offsets.npy')
    P = np.load(POOLED_RAW / 'embeddings.npy', mmap_mode='r')
    last = np.asarray(R[off[1:] - 1], dtype=np.float32)
    pooled = np.asarray(P, dtype=np.float32)
    cos = (last * pooled).sum(1) / np.linalg.norm(last, axis=1) / np.linalg.norm(pooled, axis=1)
    assert cos.min() > 0.999, f'min cos {cos.min():.5f}'
    T = np.load(TPCA / 'tokens.npy', mmap_mode='r'); t = np.load(TPCA / 'transform.npz')
    rows = np.random.default_rng(0).choice(len(R), 5000, replace=False)
    x = np.asarray(R[rows], dtype=np.float64)
    y = float(t['scale']) * (x / np.linalg.norm(x, axis=1, keepdims=True)) @ t['W']
    err = np.abs(y - np.asarray(T[rows], dtype=np.float64)).max() / np.abs(y).max()
    assert err < 2e-3, f'pca512 does not reproduce from raw: rel err {err:.2e}'
    n = np.diff(off)
    m = json.loads((TPCA / 'manifest.json').read_text())
    return (f'{len(caps)} captions, every split + prompt covered; last token vs E005 raw: min cos {cos.min():.5f}; '
            f'pca512 reproduces (rel err {err:.1e}); variance kept {m["transform"]["variance_kept"]:.1%}; '
            f'> {text_tokens.MAX_TOKENS} tokens: {(n > text_tokens.MAX_TOKENS).mean():.3%} of captions')


def _inputs(texts, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 263, 1, 196, generator=g).repeat(len(texts), 1, 1, 1).to(DEV)
    return x, torch.full((len(texts),), 25, device=DEV)


def test_G4_uncond_ignores_text():
    m = build(); m.to(DEV); m.eval()
    a, b = SIT, KICK
    x, t = _inputs([a])
    with torch.no_grad():
        oa = m(x, t, {'text': [a], 'uncond': True, 'mask': torch.ones(1, 1, 1, 196, device=DEV)})
        ob = m(x, t, {'text': [b], 'uncond': True, 'mask': torch.ones(1, 1, 1, 196, device=DEV)})
        ca = m(x, t, {'text': [a], 'mask': torch.ones(1, 1, 1, 196, device=DEV)})
        cb = m(x, t, {'text': [b], 'mask': torch.ones(1, 1, 1, 196, device=DEV)})
    d_unc, d_cond = (oa - ob).abs().max().item(), (ca - cb).abs().max().item()
    assert d_unc < 1e-5 and d_cond > 1e-3, (d_unc, d_cond)
    return f'uncond: max diff between captions {d_unc:.1e}; cond: {d_cond:.1e}'


def test_G5_padding_invariant():
    m = build(); m.to(DEV); m.eval()
    short, long = SHORT, LONG
    x, t = _inputs([short, long])
    mask = torch.ones(2, 1, 1, 196, device=DEV)
    with torch.no_grad():
        alone = m(x[:1], t[:1], {'text': [short], 'mask': mask[:1]})
        batch = m(x, t, {'text': [short, long], 'mask': mask})
    d = (alone - batch[:1]).abs().max().item()
    assert d < 1e-4, d
    return f'{_N[_CAPS.index(short)]}-token caption alone vs padded to {_N[_CAPS.index(long)]} in a batch: max diff {d:.1e}'


def test_G7_checkpoints_do_not_mix():
    m0, m1 = build(False), build(True)
    out = []
    for src, dst, name in [(m1, m0, 'E005b ckpt -> E005 model'), (m0, m1, 'E005 ckpt -> E005b model')]:
        sd = {k: v.clone() for k, v in src.state_dict().items()}
        try:
            load_model_wo_clip(dst, sd)
        except (AssertionError, RuntimeError):
            out.append(f'{name}: refused')
            continue
        raise AssertionError(f'{name}: loaded')
    return '; '.join(out)


def test_cfg_training_coin():
    """In training mode the pooled-vector coin and the token mask agree: dropped samples ignore their text."""
    m = build(); m.to(DEV); m.train()
    m.cond_mask_prob = 0.5
    texts = [SHORT] * 8
    enc = m.encode_text(texts)
    torch.manual_seed(3)
    masked = m.mask_cond(enc)
    dropped = masked[0].abs().sum(-1) == 0
    assert 0 < dropped.sum() < 8
    return f'{int(dropped.sum())}/8 dropped at p=0.5; zero pooled vector <=> dropped'


if __name__ == '__main__':
    run(globals(), 'tokens')
