"""E006-0: how much does converting real motions 263-D -> joints -> 263-D cost on the 263-D evaluator?
(spec docs/superpowers/specs/2026-12-16-e006-noise-scale-design.md, section 6). No model, no training; ~20-30 min.

Run from baselines/mdm with its venv:
    .venv/bin/python ../../experiments/noise_scale/roundtrip_check.py [--reps 3]

E007 would generate joint positions (XYZ) and have to be scored by the 263-D evaluator (Guo et al.). The only way
there is HumanML3D's own feature extraction (motion_process.process_file: uniform skeleton, put on floor, face Z+,
inverse kinematics for the 6D rotations, velocities, foot contacts). This script measures what that step alone costs,
on real test motions:
  * every test motion (incl. the text-segment sub-clips the eval loader uses) goes 263-D -> recover_from_ric -> joints
    -> process_file -> 263-D (the last frame is repeated, process_file returns one frame fewer, so crops are unchanged);
  * the eval loader (test split, 'gt' mode, batch 32) is run with the same seed over the original and the converted
    motions, so both see the same crops and captions: FID(converted vs original), R-precision, MM-Dist of both;
  * reference: FID of the original motions against themselves with another seed (different crops), the usual noise
    floor of GT-vs-GT FID; and a same-seed rerun of the original, which must give identical embeddings (pairing check);
  * per-block feature error (in Std units) and physics of real motions (jerk, foot slide, floating, bone error).
Writes save/E006_0_roundtrip/result.json and experiments/noise_scale/ROUNDTRIP.md.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [os.getcwd(), str(ROOT / 'scripts')]

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.backends.cuda.enable_mem_efficient_sdp(False)  # faulty kernel on the lab PC
torch.multiprocessing.set_sharing_strategy('file_system')
import data_loaders.humanml.scripts.motion_process as mp  # noqa: E402
from data_loaders.humanml.common.skeleton import Skeleton  # noqa: E402
from data_loaders.humanml.utils.paramUtil import t2m_raw_offsets, t2m_kinematic_chain  # noqa: E402
from data_loaders.get_data import get_dataset_loader  # noqa: E402
from data_loaders.humanml.networks.evaluator_wrapper import EvaluatorMDMWrapper  # noqa: E402
from data_loaders.humanml.utils.metrics import (calculate_activation_statistics, calculate_frechet_distance,  # noqa: E402
                                                 calculate_top_k, euclidean_distance_matrix)
from utils.fixseed import fixseed  # noqa: E402
from motion_stats import stats  # noqa: E402

BLOCKS = {'root (4)': slice(0, 4), 'local positions (63)': slice(4, 67), '6D rotations (126)': slice(67, 193),
          'velocities (66)': slice(193, 259), 'foot contacts (4)': slice(259, 263)}


def setup_process_file():
    """motion_process.process_file reads module globals that its own __main__ sets; set them the same way.
    Target skeleton: HumanML3D's reference clip 000021 (new_joints already carries the uniform skeleton)."""
    mp.l_idx1, mp.l_idx2 = 5, 8
    mp.fid_r, mp.fid_l = [8, 11], [7, 10]
    mp.face_joint_indx = [2, 1, 17, 16]
    mp.n_raw_offsets = torch.from_numpy(t2m_raw_offsets)
    mp.kinematic_chain = t2m_kinematic_chain
    ex = torch.from_numpy(np.load('dataset/HumanML3D/new_joints/000021.npy'))
    mp.tgt_offsets = Skeleton(mp.n_raw_offsets, mp.kinematic_chain, 'cpu').get_offsets_joints(ex[0])


def joints_of(raw):
    return mp.recover_from_ric(torch.from_numpy(raw).float(), 22).numpy()


def roundtrip(raw):
    """raw 263-D [T, 263] -> joints -> 263-D [T, 263] (last frame repeated)."""
    v, _, _, _ = mp.process_file(joints_of(raw).copy(), 0.002)
    return np.concatenate([v, v[-1:]], 0).astype(raw.dtype)


def run_pass(loader, wrapper, seed):
    fixseed(seed)
    acts, top, match, n = [], np.zeros(3), 0.0, 0
    with torch.no_grad():
        for word_emb, pos_ohot, _, sent_len, motion, m_len, _ in loader:
            t, m = wrapper.get_co_embeddings(word_emb, pos_ohot, sent_len, motion, m_len)
            d = euclidean_distance_matrix(t.cpu().numpy(), m.cpu().numpy())
            match += d.trace()
            top += calculate_top_k(np.argsort(d, axis=1), top_k=3).sum(0)
            n += len(d)
            acts.append(m.cpu().numpy())
    return np.concatenate(acts), top / n, match / n


def fid(a, b):
    return float(calculate_frechet_distance(*calculate_activation_statistics(a), *calculate_activation_statistics(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--seed', type=int, default=10)
    ap.add_argument('--out', type=Path, default=Path('save/E006_0_roundtrip'))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = torch.device('cuda')
    setup_process_file()
    fixseed(a.seed)
    loader = get_dataset_loader(name='humanml', batch_size=32, num_frames=None, split='test', hml_mode='gt')
    ds = loader.dataset.t2m_dataset
    wrapper = EvaluatorMDMWrapper('humanml', dev)
    std = np.load('dataset/HumanML3D/Std.npy')
    res = {'reps': a.reps, 'seed': a.seed, 'n_entries': len(ds.data_dict), 'rep': []}

    # Physics of real motions and the conversion error per feature block (every eval entry, before any change).
    originals = {k: v['motion'] for k, v in ds.data_dict.items()}
    phys = {k: [] for k in ['jerk', 'slide_cms', 'float_pct', 'bone_cm']}
    phys_rt = {k: [] for k in phys}
    err = {b: [] for b in BLOCKS}
    converted, failed = {}, []
    for i, (name, raw) in enumerate(originals.items()):
        try:
            rt = roundtrip(raw)
        except Exception as e:  # noqa: BLE001  (report, keep the original)
            failed.append((name, repr(e)[:120]))
            continue
        converted[name] = rt
        s, s2 = stats(joints_of(raw))[0], stats(joints_of(rt))[0]
        for k in phys:
            phys[k].append(s[k]); phys_rt[k].append(s2[k])
        d = np.abs(rt[:-1] - raw[:-1]) / std
        for b, sl in BLOCKS.items():
            err[b].append(float(d[:, sl].mean()))
        if i % 1000 == 0:
            print(f'converted {i}/{len(originals)} ({time.time() - t0:.0f} s)', flush=True)
    res['failed'] = failed
    res['physics_real'] = {k: float(np.nanmean(v)) for k, v in phys.items()}
    res['physics_converted'] = {k: float(np.nanmean(v)) for k, v in phys_rt.items()}
    res['feature_error_std_units'] = {b: float(np.mean(v)) for b, v in err.items()}

    for r in range(a.reps):
        seed = a.seed + r
        for k, v in originals.items():
            ds.data_dict[k]['motion'] = v
        act_o, top_o, mm_o = run_pass(loader, wrapper, seed)
        act_o2, _, _ = run_pass(loader, wrapper, seed)                 # pairing check: must be identical
        act_ref, _, _ = run_pass(loader, wrapper, seed + 1000)          # other crops: GT-vs-GT noise floor
        for k, v in converted.items():
            ds.data_dict[k]['motion'] = v
        act_c, top_c, mm_c = run_pass(loader, wrapper, seed)
        row = dict(seed=seed, pairing_max_diff=float(np.abs(act_o - act_o2).max()),
                   fid_converted_vs_original=fid(act_c, act_o), fid_original_other_crops=fid(act_ref, act_o),
                   r_precision_original=top_o.tolist(), r_precision_converted=top_c.tolist(),
                   mm_dist_original=float(mm_o), mm_dist_converted=float(mm_c),
                   embedding_shift_mean=float(np.linalg.norm(act_c - act_o, axis=1).mean()),
                   embedding_norm_mean=float(np.linalg.norm(act_o, axis=1).mean()))
        res['rep'].append(row)
        print(json.dumps(row), flush=True)
    res['seconds'] = round(time.time() - t0)
    (a.out / 'result.json').write_text(json.dumps(res, indent=1))
    write_md(res, ROOT / 'experiments/noise_scale/ROUNDTRIP.md')
    print(f'wrote {a.out / "result.json"} and experiments/noise_scale/ROUNDTRIP.md ({res["seconds"]} s)')


def write_md(res, path):
    R = res['rep']
    m = lambda k: np.mean([r[k] for r in R])
    rp = lambda k, i: np.mean([r[k][i] for r in R])
    lines = ['# E006-0: cost of the 263-D → joints → 263-D conversion on the 263-D evaluator', '',
             f'Generated {time.strftime("%Y-%m-%d %H:%M")} by `experiments/noise_scale/roundtrip_check.py`. '
             f'Test split, {res["n_entries"]} eval entries (clips and text segments), {res["reps"]} passes of the eval '
             f'loader (batch 32), original and converted motions with the same crops and captions. '
             f'{len(res["failed"])} conversions failed (original kept).', '',
             '| | original | converted |', '|---|---|---|',
             f'| FID vs original motions (same crops) | 0 | {m("fid_converted_vs_original"):.4f} |',
             f'| FID, original vs original with other crops (noise floor) | {m("fid_original_other_crops"):.4f} | |',
             f'| R@1 / R@3 | {rp("r_precision_original", 0):.3f} / {rp("r_precision_original", 2):.3f} | '
             f'{rp("r_precision_converted", 0):.3f} / {rp("r_precision_converted", 2):.3f} |',
             f'| MM-Dist | {m("mm_dist_original"):.3f} | {m("mm_dist_converted"):.3f} |',
             f'| mean embedding shift / embedding norm | | {m("embedding_shift_mean"):.3f} / {m("embedding_norm_mean"):.2f} |',
             '', f'Pairing check (same seed twice, max embedding difference): {max(r["pairing_max_diff"] for r in R):.2e}.', '',
             '**Feature error of the conversion** (mean |Δ| in units of the dataset Std, per block; the evaluator '
             'ignores the foot contacts):', '', '| block | error |', '|---|---|']
    lines += [f'| {b} | {v:.4f} |' for b, v in res['feature_error_std_units'].items()]
    lines += ['', '**Physics of real test motions** (reference for the new metrics):', '',
              '| | jerk m/s³ | foot slide cm/s | floating % | bone error cm |', '|---|---|---|---|---|',
              '| real | ' + ' | '.join(f'{res["physics_real"][k]:.3f}' for k in ['jerk', 'slide_cms', 'float_pct', 'bone_cm']) + ' |',
              '| real, converted | ' + ' | '.join(f'{res["physics_converted"][k]:.3f}' for k in ['jerk', 'slide_cms', 'float_pct', 'bone_cm']) + ' |',
              '', 'Reading: E007 (XYZ) can be judged on the 263-D evaluator if the converted FID is small next to the '
              'differences we care about (E005d window FID 0.309; decisions hinge on ~0.03–0.05). Subtract nothing; '
              'report it as the floor next to every E007 number.']
    path.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
