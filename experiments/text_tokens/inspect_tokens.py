"""What does Qwen3-Embedding-4B give per token? Run from baselines/mdm:
    PYTHONPATH=../../mdm_assets/pylibs_qwen .venv/bin/python ../../experiments/text_tokens/inspect_tokens.py
Prints: output shapes, special tokens, token-count distribution over all HumanML3D captions, per-position
norms (outlier tokens), and how causal attention shows up (identical prefixes give identical states)."""
import sys
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/text_encoder'))
from build_store import caption_universe  # noqa: E402

from transformers import AutoModel, AutoTokenizer  # noqa: E402

NAME, REV = 'Qwen/Qwen3-Embedding-4B', '5cf2132abc99cad020ac570b19d031efec650f2b'
tok = AutoTokenizer.from_pretrained(NAME, revision=REV, padding_side='left')
model = AutoModel.from_pretrained(NAME, revision=REV, torch_dtype=torch.bfloat16).cuda().eval()

# 1. shapes and special tokens
texts = ['a person kicks with their right leg and then punches with their left hand.',
         'a man sits down, then stands up.']
b = tok(texts, padding=True, return_tensors='pt').to('cuda')
with torch.no_grad():
    out = model(**b, output_hidden_states=True)
print('last_hidden_state', tuple(out.last_hidden_state.shape), out.last_hidden_state.dtype,
      '| layers returned:', len(out.hidden_states))
for i, t in enumerate(texts):
    ids = b.input_ids[i][b.attention_mask[i].bool()].tolist()
    print(f'  {len(ids)} tokens:', tok.convert_ids_to_tokens(ids))

# 2. token counts over every caption
caps = caption_universe()
n = np.array([len(x) for x in tok(caps, add_special_tokens=True).input_ids])
print(f'\n{len(caps)} captions; tokens/caption: mean {n.mean():.1f}, median {np.median(n):.0f}, '
      f'p90 {np.percentile(n, 90):.0f}, p99 {np.percentile(n, 99):.0f}, max {n.max()}; total {n.sum():,}')
for d, by in [(2560, 2), (512, 2)]:
    print(f'  store at {d}-D, {8*by}-bit: {n.sum()*d*by/2**30:.2f} GiB')

# 3. per-position norms (outlier / attention-sink tokens)
with torch.no_grad():
    sample = caps[::200][:256]
    bb = tok(sample, padding=True, return_tensors='pt').to('cuda')
    h = model(**bb).last_hidden_state.float()
m = bb.attention_mask.bool()
L = m.sum(1)
norms = h.norm(dim=-1)
first = torch.stack([norms[i, m.shape[1] - L[i]] for i in range(len(sample))])
last = norms[:, -1]
mid = torch.cat([norms[i, m.shape[1] - L[i] + 1:-1] for i in range(len(sample))])
print(f'\nhidden-state norm: first token {first.median():.0f}, middle tokens {mid.median():.0f} '
      f'(p99 {mid.quantile(.99):.0f}), last token {last.median():.0f}')
top = h.abs().amax(dim=(0, 1)).topk(5)
print('  largest-|value| channels:', top.indices.tolist(), [f'{v:.0f}' for v in top.values.tolist()],
      '| median |value|', f'{h[m].abs().median():.2f}')

# 4. causal attention: same prefix -> identical states; order pair
pairs = [('a person kicks with their right leg.', 'a person kicks with their left leg.'),
         ('a man sits down, then stands up.', 'a man stands up, then sits down.')]
for a, c in pairs:
    ea = tok(a, return_tensors='pt').to('cuda'); ec = tok(c, return_tensors='pt').to('cuda')
    with torch.no_grad():
        ha = model(**ea).last_hidden_state[0].float(); hc = model(**ec).last_hidden_state[0].float()
    k = min(len(ha), len(hc))
    cs = torch.nn.functional.cosine_similarity(ha[:k], hc[:k], dim=-1)
    ta = tok.convert_ids_to_tokens(ea.input_ids[0][:k])
    print(f'\n"{a}" vs "{c}"\n  per-position cos:', ' '.join(f'{t}:{v:.2f}' for t, v in zip(ta, cs.tolist())))
    lt = torch.nn.functional.cosine_similarity(ha[-1:], hc[-1:]).item()
    mp = torch.nn.functional.cosine_similarity(ha.mean(0, keepdim=True), hc.mean(0, keepdim=True)).item()
    print(f'  last-token cos {lt:.3f} | mean-pooled cos {mp:.3f}')
