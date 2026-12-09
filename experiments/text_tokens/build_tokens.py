"""Build the per-token Qwen stores for E005b (spec: docs/superpowers/specs/2026-12-09-e005b-qwen-token-text-design.md).

Run from baselines/mdm, in this order:
    PYTHONPATH=../../mdm_assets/pylibs_qwen .venv/bin/python ../../experiments/text_tokens/build_tokens.py raw
    .venv/bin/python ../../experiments/text_tokens/build_tokens.py pca512
    PYTHONPATH=../../mdm_assets/pylibs_qwen .venv/bin/python ../../experiments/text_tokens/build_tokens.py add-extras --texts FILE

Output in mdm_assets/text_store/qwen3-emb-4b/tokens/{raw,pca512}/:
    tokens.npy   float16 [total_tokens, D]   (raw: D = 2560, last hidden layer; pca512: D = 512)
    offsets.npy  int64 [N + 1]                caption i owns rows offsets[i]:offsets[i+1]
    captions.json                             same order as every other store (row i <-> caption i)
    manifest.json                             encoder, revision, sha256 of tokens.npy, transform, ...
Extras (prompts added later, visualization only) go to extra_tokens.npy / extra_offsets.npy / extra_captions.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/text_encoder'))
from build_store import QWEN, QWEN_REV, RAW as POOLED_RAW, CLIP, caption_universe, split_captions, sha256  # noqa: E402

TOK = ROOT / 'mdm_assets/text_store/qwen3-emb-4b/tokens'
TRAW, TPCA = TOK / 'raw', TOK / 'pca512'


def load_qwen():
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV, padding_side='right')
    model = AutoModel.from_pretrained(QWEN, revision=QWEN_REV, torch_dtype=torch.bfloat16).cuda().eval()
    return tok, model


@torch.no_grad()
def encode_tokens(texts, tok, model, bs=64):
    """Per-token last-layer states, float16, one array per text. Right padding: with causal attention the
    real tokens never see the padding. Sorted by length so batches are nearly unpadded (reproducible)."""
    order = sorted(range(len(texts)), key=lambda i: (len(tok(texts[i]).input_ids), texts[i]))
    out = [None] * len(texts)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        b = tok([texts[i] for i in idx], padding=True, return_tensors='pt').to('cuda')
        h = model(**b).last_hidden_state.float()
        for j, i in enumerate(idx):
            out[i] = h[j, : int(b.attention_mask[j].sum())].half().cpu().numpy()
    return out


def pack(arrs):
    offsets = np.zeros(len(arrs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(a) for a in arrs])
    return np.concatenate(arrs), offsets


def write(d, tokens, offsets, caps, **meta):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'tokens.npy', tokens)
    np.save(d / 'offsets.npy', offsets)
    (d / 'captions.json').write_text(json.dumps(caps))
    import transformers
    m = dict(meta, n=len(caps), total_tokens=int(offsets[-1]), dim=int(tokens.shape[1]), dtype='float16',
             sha256=sha256(d / 'tokens.npy'), offsets_sha256=sha256(d / 'offsets.npy'),
             built=time.strftime('%Y-%m-%d %H:%M:%S'), torch=torch.__version__)
    if 'transformers' not in m:
        m['transformers'] = transformers.__version__ if 'transformers' in sys.modules else None
    (d / 'manifest.json').write_text(json.dumps(m, indent=1))
    print(f'wrote {d}: {len(caps)} captions, {offsets[-1]:,} tokens x {tokens.shape[1]}')


def build_raw():
    caps = caption_universe()
    assert caps == json.loads((POOLED_RAW / 'captions.json').read_text()), 'caption order differs from E005 store'
    tok, model = load_qwen()
    t0 = time.time()
    arrs = encode_tokens(caps, tok, model)
    tokens, offsets = pack(arrs)
    print(f'encoded in {time.time() - t0:.0f} s')
    import transformers
    write(TRAW, tokens, offsets, caps, encoder=QWEN, revision=QWEN_REV, compute_dtype='bfloat16',
          layer='last hidden state (after final norm)', padding='right (causal: real tokens unaffected)',
          instruction='', transformers=transformers.__version__)


def build_pca512(k=512, chunk=200_000):
    """E005's recipe refitted on tokens: L2-normalise each token -> PCA on all tokens of the train captions
    (centred for the fit) -> project uncentred -> scale so the mean train token norm equals CLIP's mean norm."""
    caps = json.loads((TRAW / 'captions.json').read_text())
    R = np.load(TRAW / 'tokens.npy', mmap_mode='r')
    off = np.load(TRAW / 'offsets.npy')
    train = split_captions('train')
    tr_rows = np.concatenate([np.arange(off[i], off[i + 1]) for i, c in enumerate(caps) if c in train])
    print(f'fit on {len(tr_rows):,} train tokens')

    def normed(rows):
        x = torch.from_numpy(np.asarray(R[rows], dtype=np.float32)).cuda()
        return x / x.norm(dim=1, keepdim=True)

    S = torch.zeros(R.shape[1], dtype=torch.float64)
    XtX = torch.zeros(R.shape[1], R.shape[1], dtype=torch.float64)
    for a in range(0, len(tr_rows), chunk):
        x = normed(tr_rows[a:a + chunk])
        S += x.sum(0).double().cpu()
        XtX += (x.T @ x).double().cpu()
    n = len(tr_rows)
    mu = S / n
    C = XtX / n - torch.outer(mu, mu)
    ev, evec = torch.linalg.eigh(C)
    top = torch.argsort(ev, descending=True)[:k]
    W = evec[:, top].float().cuda()
    variance_kept = float(ev[top].sum() / ev.sum())

    Y = np.empty((R.shape[0], k), dtype=np.float32)
    for a in range(0, R.shape[0], chunk):
        Y[a:a + chunk] = (normed(np.arange(a, min(a + chunk, R.shape[0]))) @ W).cpu().numpy()
    clip_norm = float(np.linalg.norm(np.load(CLIP / 'embeddings.npy')[[i for i, c in enumerate(caps) if c in train]],
                                     axis=1).mean())
    scale = clip_norm / float(np.linalg.norm(Y[tr_rows], axis=1).mean())
    TPCA.mkdir(parents=True, exist_ok=True)
    np.savez(TPCA / 'transform.npz', W=W.double().cpu().numpy(), scale=scale)
    raw_m = json.loads((TRAW / 'manifest.json').read_text())
    write(TPCA, (scale * Y).astype(np.float16), off, caps, encoder=raw_m['encoder'], revision=raw_m['revision'],
          source=str(TRAW.relative_to(ROOT)), source_sha256=raw_m['sha256'],
          transform=dict(kind='l2 per token -> PCA (fit on %d tokens of train captions, centred) -> project '
                              'uncentred -> scale' % n, k=k, variance_kept=variance_kept, scale=scale,
                         clip_mean_norm=clip_norm, transform_sha256=sha256(TPCA / 'transform.npz')))
    print(f'variance kept {variance_kept:.1%}, scale {scale:.3f}')


def add_extras(path):
    """Encode extra prompts (visualization only) into the extras files of raw and pca512."""
    texts = [t.strip() for t in Path(path).read_text().splitlines() if t.strip()]
    have = set(json.loads((TRAW / 'captions.json').read_text()))
    if (TRAW / 'extra_captions.json').exists():
        have |= set(json.loads((TRAW / 'extra_captions.json').read_text()))
    texts = [t for t in dict.fromkeys(texts) if t not in have]
    if not texts:
        print('nothing new'); return
    tok, model = load_qwen()
    arrs = encode_tokens(texts, tok, model)
    t = np.load(TPCA / 'transform.npz')
    parr = [(float(t['scale']) * (a.astype(np.float32) / np.linalg.norm(a.astype(np.float32), axis=1, keepdims=True))
             @ t['W']).astype(np.float16) for a in arrs]
    for d, new in [(TRAW, arrs), (TPCA, parr)]:
        caps = json.loads((d / 'extra_captions.json').read_text()) if (d / 'extra_captions.json').exists() else []
        old = [] if not caps else np.split(np.load(d / 'extra_tokens.npy'), np.load(d / 'extra_offsets.npy')[1:-1])
        tokens, offsets = pack(list(old) + list(new))
        np.save(d / 'extra_tokens.npy', tokens); np.save(d / 'extra_offsets.npy', offsets)
        (d / 'extra_captions.json').write_text(json.dumps(caps + texts))
    print(f'added {len(texts)} extra prompts')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['raw', 'pca512', 'add-extras'])
    ap.add_argument('--texts', help='add-extras: file with one prompt per line')
    a = ap.parse_args()
    {'raw': build_raw, 'pca512': build_pca512, 'add-extras': lambda: add_extras(a.texts)}[a.what]()
