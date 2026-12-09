"""Does E005's PCA-512 (fit on last-token vectors) also fit the other tokens? Run from baselines/mdm:
    PYTHONPATH=../../mdm_assets/pylibs_qwen .venv/bin/python ../../experiments/text_tokens/pca_fit_tokens.py
Encodes 3000 train captions token by token (last layer), L2-normalises each token as E005 does, and reports
the share of variance (centred) and of energy (uncentred, what the model sees) that E005's W keeps, for the
final token vs all other tokens, next to a PCA-512 fit on the tokens themselves (fit on half, scored on the other)."""
import random
import sys
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/text_encoder'))
from build_store import split_captions  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

NAME, REV = 'Qwen/Qwen3-Embedding-4B', '5cf2132abc99cad020ac570b19d031efec650f2b'
tok = AutoTokenizer.from_pretrained(NAME, revision=REV, padding_side='right')
model = AutoModel.from_pretrained(NAME, revision=REV, torch_dtype=torch.bfloat16).cuda().eval()
W = np.load(ROOT / 'mdm_assets/text_store/qwen3-emb-4b/pca512/transform.npz')['W']

caps = sorted(split_captions('train'))
random.Random(0).shuffle(caps)
caps = caps[:3000]
last, other = [], []
with torch.no_grad():
    for i in range(0, len(caps), 64):
        b = tok(caps[i:i + 64], padding=True, return_tensors='pt').to('cuda')
        h = model(**b).last_hidden_state.float().cpu().numpy()
        L = b.attention_mask.sum(1).tolist()
        for j, n in enumerate(L):
            last.append(h[j, n - 1]); other.append(h[j, :n - 1])
last = np.stack(last); other = np.concatenate(other)
norm = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
last, other = norm(last), norm(other)
print(f'{len(last)} captions, {len(other)} non-final tokens')


def kept(X, P):
    Xc = X - X.mean(0)
    return (np.linalg.norm(Xc @ P) ** 2 / np.linalg.norm(Xc) ** 2,
            np.linalg.norm(X @ P) ** 2 / np.linalg.norm(X) ** 2)


rng = np.random.default_rng(0)
idx = rng.permutation(len(other)); fit, held = other[idx[: len(idx) // 2]], other[idx[len(idx) // 2:]]
C = np.cov(fit - fit.mean(0), rowvar=False)
ev, evec = np.linalg.eigh(C)
Wt = evec[:, np.argsort(ev)[::-1][:512]]
for name, X in [('final token (= E005 input)', last), ('other tokens (held-out half)', held)]:
    a = kept(X, W); b = kept(X, Wt)
    print(f'{name:30s} E005 W: variance {a[0]:.1%}, energy {a[1]:.1%} | token-fitted PCA: variance {b[0]:.1%}, energy {b[1]:.1%}')
cos = (last.mean(0) @ other.mean(0)) / np.linalg.norm(last.mean(0)) / np.linalg.norm(other.mean(0))
print(f'cos(mean final token, mean other token) = {cos:.3f}')
