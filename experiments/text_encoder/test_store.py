"""Checks of the embedding store (spec section 1-2, gates G2 and G5). Run from baselines/mdm:
    .venv/bin/python ../../experiments/text_encoder/test_store.py [test_name ...]
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'experiments/text_probe'))
sys.path.insert(0, '.')
from testlib import run  # noqa: E402

STORE = ROOT / 'mdm_assets/text_store'
CLIP, RAW, PCA = STORE / 'clip-vitb32-mdm', STORE / 'qwen3-emb-4b/raw', STORE / 'qwen3-emb-4b/pca512'
DATA = ROOT / 'mdm_assets/dataset/HumanML3D'


def load(d):
    return np.load(d / 'embeddings.npy', mmap_mode='r'), json.loads((d / 'captions.json').read_text()), \
        json.loads((d / 'manifest.json').read_text())


def train_captions():
    out = set()
    for mid in (DATA / 'train.txt').read_text().split():
        f = DATA / f'texts/{mid}.txt'
        if f.exists():
            out |= {l.split('#')[0] for l in f.read_text().splitlines() if l.split('#')[0]}
    return sorted(out)


def test_same_captions():
    caps = [load(d)[1] for d in (CLIP, RAW, PCA)]
    assert caps[0] == caps[1] == caps[2], 'stores list different captions'
    assert len(caps[0]) >= 55864, f'only {len(caps[0])} captions'
    prompts = [p['text'] for p in json.loads((ROOT / 'experiments/visualize/prompts.json').read_text())['prompts']]
    assert set(prompts) <= set(caps[0]), 'visualization prompts missing'
    return f'{len(caps[0])} captions'


def test_hashes():
    for d in (CLIP, RAW, PCA):
        m = load(d)[2]
        h = hashlib.sha256((d / 'embeddings.npy').read_bytes()).hexdigest()
        assert m['sha256'] == h, f'{d.name}: manifest {m["sha256"][:12]} != file {h[:12]}'
    assert load(PCA)[2]['source_sha256'] == load(RAW)[2]['sha256'], 'pca512 not derived from this raw store'
    return 'manifest hashes match files'


def test_clip_matches_live():
    """G2: the CLIP store equals what MDM computes live."""
    from utils.model_util import create_model_and_diffusion
    E, caps, m = load(CLIP)
    assert m['dim'] == 512
    args = SimpleNamespace(**json.loads((ROOT / 'mdm_assets/save/E003_mdm50_baseline/args.json').read_text()))
    model, _ = create_model_and_diffusion(args, SimpleNamespace(dataset=SimpleNamespace()))
    model.to('cuda')
    model.eval()
    idx = np.random.default_rng(0).choice(len(caps), 2000, replace=False)
    with torch.no_grad():
        live = torch.cat([model.clip_encode_text([caps[i] for i in idx[j:j + 200]])[0].cpu()
                          for j in range(0, 2000, 200)])
    diff = (live - torch.from_numpy(np.asarray(E[idx]))).abs().max().item()
    assert diff <= 1e-3, f'max abs diff {diff:.2e}'
    return f'max abs diff {diff:.2e} over 2000 captions'


def test_qwen_matches_probe():
    """G5a: the raw Qwen store holds the vectors the probe tested."""
    import probe
    E, caps, m = load(RAW)
    assert m['dim'] == 2560 and m['revision'] == '5cf2132abc99cad020ac570b19d031efec650f2b'
    ref = torch.load(ROOT / 'mdm_assets/text_probe/text_qwen4b.pt')['train']
    pc = [c for c, *_ in probe.captions('train')]
    row = {c: i for i, c in enumerate(caps)}
    sel = list(range(0, len(pc), max(1, len(pc) // 500)))[:500]
    a = torch.from_numpy(np.stack([E[row[pc[i]]] for i in sel])).float()
    b = ref[sel].float()
    # Same model, different batches: bf16 rounding differs with the amount of left padding
    # (measured: mean 1.6%, max 4.7%; two different captions differ by ~90%).
    rel = ((a - b).norm(dim=1) / b.norm(dim=1)).max().item()
    cos = torch.nn.functional.cosine_similarity(a, b).min().item()
    assert rel <= 5e-2 and cos >= 0.998, f'max relative diff {rel:.3e}, min cosine {cos:.5f}'
    return f'max relative diff {rel:.2e}, min cosine {cos:.5f} over {len(sel)} captions'


def test_pca512():
    E, caps, m = load(PCA)
    R = load(RAW)[0]
    t = np.load(PCA / 'transform.npz')
    W, scale = t['W'], float(t['scale'])
    assert m['dim'] == 512 and W.shape == (2560, 512)
    assert np.abs(W.T @ W - np.eye(512)).max() < 1e-4, 'W columns not orthonormal'
    idx = np.arange(0, len(caps), 97)
    x = np.asarray(R[idx], np.float64)
    want = scale * (x / np.linalg.norm(x, axis=1, keepdims=True)) @ W
    assert np.abs(want - np.asarray(E[idx])).max() < 1e-4, 'pca512 != scale * l2(raw) @ W'
    row = {c: i for i, c in enumerate(caps)}
    tr = np.array(sorted(row[c] for c in train_captions()))
    pca_norm = np.linalg.norm(np.asarray(E[tr]), axis=1).mean()
    clip_norm = np.linalg.norm(np.asarray(load(CLIP)[0][tr]), axis=1).mean()
    assert abs(pca_norm - clip_norm) < 1e-3, f'mean norm {pca_norm:.4f} != CLIP {clip_norm:.4f}'
    assert abs(m['transform']['clip_mean_norm'] - clip_norm) < 1e-3
    return f'mean norm {pca_norm:.3f} (CLIP {clip_norm:.3f}), variance kept {m["transform"]["variance_kept"]:.1%}'


def test_triples():
    """G5b: the stored transform keeps the concept separation the probe measured (73%)."""
    import probe
    tri = json.loads((ROOT / 'experiments/text_probe/triples.json').read_text())
    n_main = sum(len(v) for k, v in tri.items() if not k.startswith('_') and 'control' not in k)
    T = torch.load(ROOT / 'mdm_assets/text_probe/text_qwen4b.pt')['triples'].double()
    t = np.load(PCA / 'transform.npz')
    Y = float(t['scale']) * torch.nn.functional.normalize(T, dim=-1) @ torch.from_numpy(t['W']).double()
    out = []
    for name, X in [('raw', T), ('pca512', Y)]:
        p = probe.triple_scores(X.view(-1, 3, X.shape[-1])[:n_main])[0].mean().item()
        assert abs(p - 0.73) <= 0.05, f'{name}: {p:.0%}'
        out.append(f'{name} {p:.0%}')
    return ', '.join(out)


if __name__ == '__main__':
    run(globals(), 'store')
