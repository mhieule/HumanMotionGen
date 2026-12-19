"""E007: normalisation statistics of global XYZ joint positions (train split). Run once from baselines/mdm:
    .venv/bin/python ../../experiments/xyz_rep/build_stats.py
XYZ = recover_from_ric(new_joint_vecs clip, 22) -> [T, 66]. Mean: per feature (66). Std: one value per axis
(x, y, z) pooled over joints and frames, repeated per joint -> [66]. Writes mdm_assets/xyz/{Mean,Std}.npy + manifest.
Clips with non-finite values are skipped (and counted).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), '.']
import motion_rep  # noqa: E402

DATA = Path('dataset/HumanML3D')


def main():
    ids = [l.strip() for l in open(DATA / 'train.txt')]
    n, s1, s2, frames, used, skipped = 0, torch.zeros(66, dtype=torch.float64), None, 0, 0, 0
    xs = []
    for i in ids:
        p = DATA / 'new_joint_vecs' / f'{i}.npy'
        if not p.exists():
            skipped += 1
            continue
        r = np.load(p)
        if not np.isfinite(r).all():
            skipped += 1
            continue
        xs.append(motion_rep.hml_to_xyz(torch.from_numpy(r)).double())
        used += 1
    x = torch.cat(xs)
    mean = x.mean(0)
    axis_std = (x - mean).view(-1, 22, 3).permute(2, 0, 1).reshape(3, -1).std(1)
    std = axis_std.repeat(22)
    out = motion_rep.XYZ_DIR
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'Mean.npy', mean.float().numpy())
    np.save(out / 'Std.npy', std.float().numpy())
    commit = subprocess.run(['git', '-C', str(motion_rep.ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                            text=True).stdout.strip()
    man = dict(split='train', clips_used=used, clips_skipped=skipped, frames=int(len(x)),
               axis_std_m=[float(v) for v in axis_std], built=time.strftime('%Y-%m-%d %H:%M:%S'), commit=commit,
               definition='mean per feature (22 joints x xyz); std one per axis pooled over joints and frames')
    (out / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == '__main__':
    main()
