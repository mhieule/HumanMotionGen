"""Build the caption-embedding stores for E005 (spec: docs/superpowers/specs/2026-12-03-e005-qwen-text-encoder-design.md).

Run from baselines/mdm, in this order (Qwen needs transformers 4.53 from the side install):
    .venv/bin/python ../../experiments/text_encoder/build_store.py clip
    PYTHONPATH=../../mdm_assets/pylibs_qwen .venv/bin/python ../../experiments/text_encoder/build_store.py qwen-raw
    .venv/bin/python ../../experiments/text_encoder/build_store.py pca512
    .venv/bin/python ../../experiments/text_encoder/build_store.py add-extras --texts FILE   # later prompts

Output in mdm_assets/text_store/: clip-vitb32-mdm/, qwen3-emb-4b/raw/, qwen3-emb-4b/pca512/, each with
embeddings.npy (float32 [N, D]), captions.json (row i <-> caption i, same order in every store) and
manifest.json. Extras go to extra_embeddings.npy / extra_captions.json and never change the main files.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'mdm_assets/dataset/HumanML3D'
STORE = ROOT / 'mdm_assets/text_store'
CLIP, RAW, PCA = STORE / 'clip-vitb32-mdm', STORE / 'qwen3-emb-4b/raw', STORE / 'qwen3-emb-4b/pca512'
QWEN, QWEN_REV = 'Qwen/Qwen3-Embedding-4B', '5cf2132abc99cad020ac570b19d031efec650f2b'
sys.path.insert(0, '.')  # baselines/mdm


def caption_universe():
    """Every distinct caption MDM's loaders can return (first #-field of every texts file, unchanged),
    plus the visualization prompts. Sorted, so every store has the same row order."""
    caps = set()
    for f in (DATA / 'texts').glob('*.txt'):
        caps |= {l.split('#')[0] for l in f.read_text().splitlines() if l.split('#')[0]}
    caps |= {p['text'] for p in json.loads((ROOT / 'experiments/visualize/prompts.json').read_text())['prompts']}
    return sorted(caps)


def split_captions(split):
    out = set()
    for mid in (DATA / f'{split}.txt').read_text().split():
        f = DATA / f'texts/{mid}.txt'
        if f.exists():
            out |= {l.split('#')[0] for l in f.read_text().splitlines() if l.split('#')[0]}
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def write(out, E, caps, **meta):
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'embeddings.npy', np.ascontiguousarray(E, dtype=np.float32))
    (out / 'captions.json').write_text(json.dumps(caps))
    meta.update(n=len(caps), dim=int(E.shape[1]), sha256=sha256(out / 'embeddings.npy'),
                built=time.strftime('%Y-%m-%d %H:%M:%S'), torch=torch.__version__)
    (out / 'manifest.json').write_text(json.dumps(meta, indent=1))
    print(f'wrote {out}: {E.shape}, sha256 {meta["sha256"][:12]}', flush=True)


def build_clip():
    """Exactly MDM's clip_encode_text (ViT-B/32, 20 tokens, fp16 model, float output)."""
    from utils.model_util import create_model_and_diffusion
    args = SimpleNamespace(**json.loads((ROOT / 'mdm_assets/save/E003_mdm50_baseline/args.json').read_text()))
    model, _ = create_model_and_diffusion(args, SimpleNamespace(dataset=SimpleNamespace()))
    model.to('cuda')
    model.eval()
    caps = caption_universe()
    with torch.no_grad():
        E = torch.cat([model.clip_encode_text(caps[i:i + 256])[0].cpu() for i in range(0, len(caps), 256)]).numpy()
    write(CLIP, E, caps, encoder='CLIP ViT-B/32 via MDM clip_encode_text (max_text_len 20)', revision='ViT-B/32')


def build_qwen_raw(bs=64):
    from transformers import AutoModel, AutoTokenizer
    import transformers
    tok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV, padding_side='left')
    model = AutoModel.from_pretrained(QWEN, revision=QWEN_REV, torch_dtype=torch.bfloat16).to('cuda').eval()
    caps = caption_universe()
    order = np.argsort([len(tok(c)['input_ids']) for c in caps], kind='stable')  # little padding, deterministic
    E = np.zeros((len(caps), model.config.hidden_size), np.float32)
    with torch.no_grad():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            b = tok([caps[j] for j in idx], padding=True, truncation=True, max_length=256, return_tensors='pt').to('cuda')
            E[idx] = model(**b).last_hidden_state[:, -1].float().cpu().numpy()
            if i % (bs * 100) == 0:
                print(f'{i}/{len(caps)}', flush=True)
    write(RAW, E, caps, encoder=QWEN, revision=QWEN_REV, dtype='bfloat16', pooling='last token (left padding)',
          instruction='', max_length=256, transformers=transformers.__version__)


def build_pca512(k=512):
    """L2-normalise -> PCA fitted on train-split captions (centred for fitting) -> project WITHOUT
    centring -> scale so the mean norm over train captions equals CLIP's (spec section 2)."""
    R = np.load(RAW / 'embeddings.npy')
    caps = json.loads((RAW / 'captions.json').read_text())
    assert caps == json.loads((CLIP / 'captions.json').read_text())
    train = split_captions('train')
    tr = np.array(sorted(i for i, c in enumerate(caps) if c in train))
    X = R.astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Xt = X[tr] - X[tr].mean(0)
    evals, evecs = np.linalg.eigh(Xt.T @ Xt / len(tr))
    top = np.argsort(evals)[::-1][:k]
    W = evecs[:, top]
    variance_kept = float(evals[top].sum() / evals.sum())
    Y = X @ W
    clip_norm = float(np.linalg.norm(np.load(CLIP / 'embeddings.npy')[tr], axis=1).mean())
    scale = clip_norm / float(np.linalg.norm(Y[tr], axis=1).mean())
    PCA.mkdir(parents=True, exist_ok=True)
    np.savez(PCA / 'transform.npz', W=W.astype(np.float64), scale=scale)
    raw_m = json.loads((RAW / 'manifest.json').read_text())
    write(PCA, scale * Y, caps, encoder=raw_m['encoder'], revision=raw_m['revision'], source=str(RAW.relative_to(ROOT)),
          source_sha256=raw_m['sha256'],
          transform=dict(kind='l2 -> PCA (fit on %d train captions, centred) -> project uncentred -> scale' % len(tr),
                         k=k, variance_kept=variance_kept, scale=scale, clip_mean_norm=clip_norm,
                         transform_sha256=sha256(PCA / 'transform.npz')))
    print(f'variance kept {variance_kept:.1%}, scale {scale:.3f}, CLIP mean norm {clip_norm:.3f}')


def add_extras(texts_file):
    """Encode extra prompts (Qwen, then the stored pca512 transform) into the extras files of raw and pca512."""
    from transformers import AutoModel, AutoTokenizer
    new = [l.strip() for l in Path(texts_file).read_text().splitlines() if l.strip()]
    known = set(json.loads((PCA / 'captions.json').read_text()))
    ex_path = PCA / 'extra_captions.json'
    extra = json.loads(ex_path.read_text()) if ex_path.exists() else []
    new = [t for t in dict.fromkeys(new) if t not in known and t not in extra]
    if not new:
        print('nothing new')
        return
    tok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV, padding_side='left')
    model = AutoModel.from_pretrained(QWEN, revision=QWEN_REV, torch_dtype=torch.bfloat16).to('cuda').eval()
    with torch.no_grad():
        b = tok(new, padding=True, truncation=True, max_length=256, return_tensors='pt').to('cuda')
        r = model(**b).last_hidden_state[:, -1].double().cpu().numpy()
    t = np.load(PCA / 'transform.npz')
    y = float(t['scale']) * (r / np.linalg.norm(r, axis=1, keepdims=True)) @ t['W']
    for d, v in [(RAW, r), (PCA, y)]:
        f = d / 'extra_embeddings.npy'
        old = np.load(f) if f.exists() else np.zeros((0, v.shape[1]), np.float32)
        np.save(f, np.concatenate([old, v.astype(np.float32)]))
        (d / 'extra_captions.json').write_text(json.dumps(extra + new))
    print(f'added {len(new)} extras')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['clip', 'qwen-raw', 'pca512', 'add-extras'])
    ap.add_argument('--texts')
    a = ap.parse_args()
    {'clip': build_clip, 'qwen-raw': build_qwen_raw, 'pca512': build_pca512,
     'add-extras': lambda: add_extras(a.texts)}[a.what]()
