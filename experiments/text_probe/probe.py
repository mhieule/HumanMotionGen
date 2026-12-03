"""Training-free test of text encoders for MDM: do they separate the concepts MDM gets wrong?

    cd HumanMotionGen && PYTHONPATH=mdm_assets/pylibs_qwen baselines/mdm/.venv/bin/python \
        experiments/text_probe/probe.py [--encoders clip_mdm clip_full qwen0.6b qwen4b qwen4b_instr tmr]

(mdm_assets/pylibs_qwen holds transformers 4.53, needed for Qwen3, without touching MDM's venv.)

1. Minimal-pair triples (triples.json): pass = cos(anchor, paraphrase) > cos(anchor, contrast).
   Raw cosine values are not comparable between encoders (CLIP's text vectors are crowded), so
   only this scale-free pass rate and the ratio d(anchor, contrast) / d(anchor, paraphrase)
   (d = 1 - cos, > 1 means the flipped concept moves the vector more than rewording) are reported.
2. Linear probe: ridge regression from each text embedding to the frozen TMR motion embedding of
   its HumanML3D motion (train split; ridge strength chosen on val). Text->motion retrieval on test
   in groups of 32 (as R-precision). Measures how much motion-relevant information the embedding
   carries that a linear map can use - a rough stand-in for "what a trained MDM could read".
   The triples are also scored after this mapping (in motion space).
3. How many HumanML3D captions MDM truncates (it keeps 20 CLIP tokens).

Embeddings are cached in mdm_assets/text_probe/. Writes experiments/text_probe/RESULTS.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC (fp32, head size > 64)

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / 'mdm_assets/dataset/HumanML3D'
CACHE = ROOT / 'mdm_assets/text_probe'
sys.path.insert(0, str(ROOT / 'experiments/tier0'))
sys.path.insert(0, str(ROOT / 'baselines/mdm'))
sys.path.insert(0, str(ROOT / 'scripts'))
DEV = torch.device('cuda')
INSTRUCT = ('Instruct: Represent this description of a human body motion, keeping which side of the body, '
            'how many repetitions, the order of actions, direction and speed.\nQuery: ')
NAMES = {'clip_mdm': 'CLIP ViT-B/32, as MDM (20 tokens)', 'clip_full': 'CLIP ViT-B/32, 77 tokens',
         'qwen0.6b': 'Qwen3-Embedding-0.6B', 'qwen4b': 'Qwen3-Embedding-4B',
         'qwen4b_instr': 'Qwen3-Embedding-4B + instruction', 'tmr': 'TMR text encoder (reference*)'}


# ---------------------------------------------------------------- encoders
class Clip:
    def __init__(self, max_tokens):
        import clip
        self.clip = clip
        self.model, _ = clip.load('ViT-B/32', device=DEV, jit=False)
        self.model.eval()
        self.max_tokens = max_tokens

    @torch.no_grad()
    def __call__(self, texts):
        if self.max_tokens:  # exactly MDM's clip_encode_text for HumanML3D
            t = self.clip.tokenize(texts, context_length=self.max_tokens + 2, truncate=True).to(DEV)
            t = torch.cat([t, torch.zeros(len(t), 77 - t.shape[1], dtype=t.dtype, device=DEV)], 1)
        else:
            t = self.clip.tokenize(texts, truncate=True).to(DEV)
        return self.model.encode_text(t).float()


class Qwen:
    def __init__(self, name, instruct=''):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, padding_side='left')
        self.model = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16).to(DEV).eval()
        self.instruct = instruct

    @torch.no_grad()
    def __call__(self, texts):
        b = self.tok([self.instruct + t for t in texts], padding=True, truncation=True, max_length=256,
                     return_tensors='pt').to(DEV)
        h = self.model(**b).last_hidden_state
        return h[:, -1].float()  # last-token pooling (left padding), as in the model card


class TMRText:
    def __init__(self):
        from scoring import TMRScorer
        self.tmr = TMRScorer(DEV)

    def __call__(self, texts):
        return self.tmr.encode_text(texts).float()


def make(name):
    return {'clip_mdm': lambda: Clip(20), 'clip_full': lambda: Clip(None),
            'qwen0.6b': lambda: Qwen('Qwen/Qwen3-Embedding-0.6B'),
            'qwen4b': lambda: Qwen('Qwen/Qwen3-Embedding-4B'),
            'qwen4b_instr': lambda: Qwen('Qwen/Qwen3-Embedding-4B', INSTRUCT),
            'tmr': TMRText}[name]()


def encode(enc, texts, bs=64):
    return torch.cat([enc(texts[i:i + bs]) for i in range(0, len(texts), bs)]).cpu()


# ---------------------------------------------------------------- data
def captions(split):
    """[(caption, motion_id, start_frame, end_frame)] for a HumanML3D split."""
    out = []
    for mid in (DATA / f'{split}.txt').read_text().split():
        f = DATA / f'texts/{mid}.txt'
        if not f.exists() or not (DATA / f'new_joint_vecs/{mid}.npy').exists():
            continue
        for line in f.read_text().splitlines():
            parts = line.strip().split('#')
            if len(parts) < 4 or not parts[0]:
                continue
            s, e = float(parts[2]), float(parts[3])
            s, e = (0.0 if np.isnan(s) else s), (0.0 if np.isnan(e) else e)
            out.append((parts[0], mid, int(s * 20), int(e * 20) if e > 0 else -1))
    return out


@torch.no_grad()
def motion_latents(items, tmr):
    """TMR motion embedding of each (motion, segment), first 196 frames like the evaluator."""
    from scoring import TMRScorer  # noqa: F401  (tmr is a TMRScorer)
    keys = sorted({(m, s, e) for _, m, s, e in items})
    lat = {}
    for i in range(0, len(keys), 256):
        chunk, raws = keys[i:i + 256], []
        for m, s, e in chunk:
            x = np.load(DATA / f'new_joint_vecs/{m}.npy')
            x = x[s:e if e > 0 else None][:196]
            raws.append(x if len(x) >= 10 else np.load(DATA / f'new_joint_vecs/{m}.npy')[:196])
        lens = [len(r) for r in raws]
        pad = np.zeros((len(raws), max(lens), 263), np.float32)
        for j, r in enumerate(raws):
            pad[j, :len(r)] = r
        z = tmr.encode_motion(torch.tensor(pad), lens).cpu()
        lat.update({k: z[j] for j, k in enumerate(chunk)})
    return torch.stack([lat[(m, s, e)] for _, m, s, e in items])


# ---------------------------------------------------------------- analysis
def cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def triple_scores(E):
    """E: [n, 3, d] embeddings of (anchor, paraphrase, contrast)."""
    sp, sc = cos(E[:, 0], E[:, 1]), cos(E[:, 0], E[:, 2])
    return (sp > sc).float(), (1 - sc) / (1 - sp).clamp_min(1e-6)


def ridge_fit(X, Y, Xv, Yv):
    mu = X.mean(0)
    Xc, Xvc = (X - mu).double().to(DEV), (Xv - mu).double().to(DEV)
    Y, Yv = Y.double().to(DEV), Yv.double().to(DEV)
    G, XtY = Xc.T @ Xc, Xc.T @ Y
    scale = G.trace() / G.shape[0]
    best = None
    for lam in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10]:
        W = torch.linalg.solve(G + lam * scale * torch.eye(G.shape[0], device=DEV, dtype=G.dtype), XtY)
        r1 = retrieval(Xvc @ W, Yv)[0]
        if best is None or r1 > best[0]:
            best = (r1, lam, W)
    W = best[2]
    return lambda Z: ((Z - mu).double().to(DEV) @ W).float().cpu(), best[1]


def retrieval(P, M, group=32, reps=5, seed=0):
    """R@1 / R@3 of text->motion within random groups of 32 (as R-precision)."""
    P = torch.nn.functional.normalize(P.float(), dim=-1)
    M = torch.nn.functional.normalize(M.float(), dim=-1)
    g = torch.Generator().manual_seed(seed)
    hits1, hits3, n = 0, 0, 0
    for _ in range(reps):
        idx = torch.randperm(len(P), generator=g)
        idx = idx[: len(idx) // group * group].view(-1, group)
        for b in idx:
            s = P[b] @ M[b].T  # [32, 32], correct motion on the diagonal
            rank = (s > s.diag()[:, None]).sum(1)
            hits1 += (rank < 1).sum().item()
            hits3 += (rank < 3).sum().item()
            n += len(b)
    return hits1 / n, hits3 / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoders', nargs='+', default=['clip_mdm', 'clip_full', 'qwen0.6b', 'qwen4b', 'qwen4b_instr', 'tmr'])
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    triples = {k: v for k, v in json.loads((HERE / 'triples.json').read_text()).items() if not k.startswith('_')}
    cats = list(triples)
    flat = [t for c in cats for tr in triples[c] for t in tr]
    split = {s: captions(s) for s in ['train', 'val', 'test']}
    print({s: len(v) for s, v in split.items()}, 'captions', flush=True)

    # motion targets (TMR motion space), cached
    mpath = CACHE / 'motion_latents.pt'
    if mpath.exists():
        M = torch.load(mpath)
    else:
        from scoring import TMRScorer
        tmr = TMRScorer(DEV)
        M = {s: motion_latents(v, tmr) for s, v in split.items()}
        torch.save(M, mpath)
        del tmr

    res = {}
    for name in a.encoders:
        cpath = CACHE / f'text_{name}.pt'
        if cpath.exists():
            T = torch.load(cpath)
        else:
            enc = make(name)
            T = {s: encode(enc, [c for c, *_ in v]) for s, v in split.items()}
            T['triples'] = encode(enc, flat)
            torch.save(T, cpath)
            del enc
            torch.cuda.empty_cache()
        E = T['triples'].view(-1, 3, T['triples'].shape[-1])
        mapf, lam = ridge_fit(T['train'], M['train'], T['val'], M['val'])
        r1, r3 = retrieval(mapf(T['test']), M['test'])
        Em = mapf(E.reshape(-1, E.shape[-1])).view(E.shape[0], 3, -1)
        r = {'dim': int(E.shape[-1]), 'lambda': lam, 'R@1': r1, 'R@3': r3, 'cats': {}}
        i = 0
        for c in cats:
            n = len(triples[c])
            p, ratio = triple_scores(E[i:i + n])
            pm, ratio_m = triple_scores(Em[i:i + n])
            r['cats'][c] = dict(pass_=p.mean().item(), ratio=ratio.median().item(),
                                pass_m=pm.mean().item(), ratio_m=ratio_m.median().item(),
                                fails=[triples[c][j][0] for j in range(n) if p[j] == 0])
            i += n
        allp, allr = triple_scores(E[:sum(len(triples[c]) for c in cats if 'control' not in c)])
        allpm, _ = triple_scores(Em[:sum(len(triples[c]) for c in cats if 'control' not in c)])
        r['all_pass'], r['all_ratio'], r['all_pass_m'] = allp.mean().item(), allr.median().item(), allpm.mean().item()
        res[name] = r
        print(f"{name:14} dim {r['dim']:5}  triples pass {r['all_pass']:.0%} (mapped {r['all_pass_m']:.0%})  "
              f"probe R@1 {r1:.3f} R@3 {r3:.3f}  (ridge {lam})", flush=True)
    (CACHE / 'results.json').write_text(json.dumps(res, indent=1))
    write_md(res, cats, triples, split)


def truncation_stats(split):
    import clip
    caps = [c for c, *_ in split['train'] + split['val'] + split['test']]
    tok = clip.simple_tokenizer.SimpleTokenizer()
    n_tok = np.array([len(tok.encode(c)) for c in caps])
    return (n_tok > 20).mean(), np.percentile(n_tok, [50, 90, 99])


def write_md(res, cats, triples, split):
    trunc, pct = truncation_stats(split)
    names = list(res)
    L = ['# Text encoder probe (no training)', '',
         '_Generated by `experiments/text_probe/probe.py`._', '',
         '## 1. Minimal pairs: does flipping one concept move the embedding more than rewording?', '',
         'Pass = cos(anchor, paraphrase) > cos(anchor, contrast). Chance-level encoders that just count shared '
         'words fail, because the contrast shares more words with the anchor. Ratio = median of '
         'd(anchor, contrast) / d(anchor, paraphrase), d = 1 − cos (> 1 = the flipped concept moves the vector '
         'more than rewording).', '',
         '| Category (n) | ' + ' | '.join(NAMES[n] for n in names) + ' |',
         '|---|' + '---|' * len(names)]
    for c in cats:
        L.append(f'| {c} ({len(triples[c])}) | ' + ' | '.join(
            f"{res[n]['cats'][c]['pass_']:.0%} · {res[n]['cats'][c]['ratio']:.2f}" for n in names) + ' |')
    L.append('| **all except control** | ' + ' | '.join(
        f"**{res[n]['all_pass']:.0%}** · {res[n]['all_ratio']:.2f}" for n in names) + ' |')
    L += ['', '## 2. Linear probe into motion space', '',
          'Ridge regression from the text embedding to the frozen TMR motion embedding (train split; ridge '
          'strength picked on val), then text→motion retrieval on test in groups of 32. The last rows score the '
          'triples again *after* this map, i.e. only the part of the difference that predicts motion.', '',
          '| | ' + ' | '.join(NAMES[n] for n in names) + ' |', '|---|' + '---|' * len(names),
          '| embedding size | ' + ' | '.join(str(res[n]['dim']) for n in names) + ' |',
          '| probe R@1 (test) | ' + ' | '.join(f"{res[n]['R@1']:.3f}" for n in names) + ' |',
          '| probe R@3 (test) | ' + ' | '.join(f"{res[n]['R@3']:.3f}" for n in names) + ' |']
    for c in cats:
        L.append(f'| triples pass after map: {c} | ' + ' | '.join(f"{res[n]['cats'][c]['pass_m']:.0%}" for n in names) + ' |')
    L.append('| **triples pass after map, all except control** | ' + ' | '.join(f"**{res[n]['all_pass_m']:.0%}**" for n in names) + ' |')
    L += ['', '\\* TMR\'s text encoder was trained contrastively against these very motion embeddings, so its probe '
          'numbers are an upper reference, not a fair competitor.', '',
          '## 3. Truncation in MDM', '',
          f'MDM keeps 20 CLIP tokens per caption. HumanML3D captions longer than that: **{trunc:.1%}** '
          f'(token count median {pct[0]:.0f}, 90th percentile {pct[1]:.0f}, 99th {pct[2]:.0f}).', '',
          '## Failed triples', '']
    for n in names:
        fails = [f'{c}: "{s}"' for c in cats for s in res[n]['cats'][c]['fails']]
        L.append(f'- **{NAMES[n]}** ({len(fails)}): ' + ('; '.join(fails) if fails else '—'))
    (HERE / 'RESULTS.md').write_text('\n'.join(L) + '\n')
    print('wrote', HERE / 'RESULTS.md')


if __name__ == '__main__':
    main()
