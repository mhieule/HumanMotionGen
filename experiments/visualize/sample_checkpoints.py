"""Sample a fixed prompt set from several checkpoints of one run, with the same noise everywhere.

Run from baselines/mdm with its venv:
    .venv/bin/python ../../experiments/visualize/sample_checkpoints.py \
        --run save/E003_mdm50_baseline --steps 25000 50000 100000 200000 400000 600000 750000 \
        --out save/E003_mdm50_baseline/vis_meeting05

For every checkpoint and seed the whole prompt batch is sampled after torch.manual_seed(seed), so
a given (prompt, seed) starts from identical noise at every checkpoint and differences come from
the weights only. MDM's default sampler: DDPM, 50 steps, CFG 2.5. Writes samples.npz (joint
positions + raw 263-D features of every sample and of the ground-truth motions) and scores.json
(TMR text-motion similarity and physics per sample).
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC (head size 128)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/tier0'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, '.')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'text_encoder'))
from text_store import install  # noqa: E402
install(allow_extras=True)  # adds --text_store (E005) and --text_tokens (E005b); extras = prompts added after the stores were built
from data_loaders.humanml.scripts.motion_process import recover_from_ric  # noqa: E402
from data_loaders.tensors import collate  # noqa: E402
from utils.model_util import create_model_and_diffusion, load_model_wo_clip  # noqa: E402
from utils.sampler_util import ClassifierFreeSampleModel  # noqa: E402
from motion_stats import stats  # noqa: E402
from scoring import TMRScorer  # noqa: E402

FPS, MAX_FRAMES = 20, 196
DATA = Path('dataset/HumanML3D')


def phys(j):
    s = stats(j)
    s = s[0] if isinstance(s, tuple) else s
    return {k: float(s[k]) for k in ['slide_cms', 'float_pct', 'jerk', 'bone_cm', 'turn_deg', 'path_m']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--steps', type=int, nargs='+', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--weights', choices=['ema', 'raw'], default='ema')
    ap.add_argument('--scale', type=float, default=2.5)
    ap.add_argument('--prompts', type=Path, default=ROOT / 'experiments/visualize/prompts.json')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device('cuda')

    prompts = json.loads(a.prompts.read_text())['prompts']
    mean, std = np.load(DATA / 'Mean.npy'), np.load(DATA / 'Std.npy')
    gt_raw, lengths = {}, []
    for p in prompts:
        if 'gt' in p:
            gt_raw[p['key']] = np.load(DATA / f'new_joint_vecs/{p["gt"]}.npy')[:MAX_FRAMES]
            lengths.append(len(gt_raw[p['key']]))
        else:
            lengths.append(min(MAX_FRAMES, int(p['seconds'] * FPS)))
    texts = [p['text'] for p in prompts]

    margs = SimpleNamespace(**json.loads((a.run / 'args.json').read_text()))
    model, diffusion = create_model_and_diffusion(margs, SimpleNamespace(dataset=SimpleNamespace()))
    _, kw = collate([{'inp': torch.zeros(263, 1, MAX_FRAMES), 'tokens': None, 'lengths': n, 'text': t}
                     for n, t in zip(lengths, texts)])
    y = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in kw['y'].items()}
    y['scale'] = torch.full((len(texts),), a.scale, device=dev)
    model.to(dev)
    model.eval()
    with torch.no_grad():
        y['text_embed'] = model.encode_text(texts)
    cfg = ClassifierFreeSampleModel(model).to(dev).eval()
    tmr = TMRScorer(dev)

    out = {'texts': np.array(texts), 'keys': np.array([p['key'] for p in prompts]),
           'lengths': np.array(lengths), 'steps': np.array(a.steps), 'seeds': np.array(a.seeds)}
    scores = {'weights': a.weights, 'scale': a.scale, 'run': str(a.run), 'samples': {}, 'gt': {}}
    for key, raw in gt_raw.items():
        j = recover_from_ric(torch.tensor(raw).float(), 22).numpy()
        out[f'gt/{key}'] = j
        sim = tmr.similarity(torch.tensor(raw)[None], [len(raw)], [texts[list(out['keys']).index(key)]])
        scores['gt'][key] = dict(tmr=float(sim[0]), **phys(j))

    shape = (len(texts), 263, 1, MAX_FRAMES)
    for step in a.steps:
        ckpt = torch.load(a.run / f'model{step:09d}.pt', map_location='cpu')
        load_model_wo_clip(model, ckpt['model_avg' if a.weights == 'ema' else 'model'])
        for seed in a.seeds:
            torch.manual_seed(seed)
            rawx = getattr(diffusion, 'raw_xyz', None)   # E007 (--motion_rep xyz): raw joints before IK
            if rawx is not None:
                rawx.clear()
            with torch.no_grad():
                s = diffusion.p_sample_loop(cfg, shape, clip_denoised=False, model_kwargs={'y': y},
                                            progress=False)
            raw = s.squeeze(2).permute(0, 2, 1).cpu().numpy() * std + mean  # [B, T, 263]
            sims = tmr.similarity(torch.tensor(raw), lengths, texts).cpu().numpy()
            joints = recover_from_ric(torch.tensor(raw).float(), 22).numpy()
            for i, p in enumerate(prompts):
                n = lengths[i]
                out[f'{step}/{seed}/{p["key"]}'] = joints[i, :n].astype(np.float16)  # mm precision, halves the file
                scores['samples'][f'{step}/{seed}/{p["key"]}'] = dict(tmr=float(sims[i]), **phys(joints[i, :n]))
                if rawx is not None:
                    scores['samples'][f'{step}/{seed}/{p["key"]}'].update(
                        {f'raw_{k}': v for k, v in phys(rawx[i][:n]).items()})
            print(f'{step:>7} seed {seed}: TMR {sims.mean():.3f}', flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / 'samples.npz', **out)
    (a.out / 'scores.json').write_text(json.dumps(scores, indent=1))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
