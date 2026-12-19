"""E007 pre-launch checks (spec docs/superpowers/specs/2026-12-19-e007-xyz-representation-design.md, section 4).
Run from baselines/mdm (~2 min):
    .venv/bin/python ../../experiments/xyz_rep/test_motion_rep.py [test_name ...]
Results go to mdm_assets/text_store/gates.json under 'xyz.' (X3 full scale: floor_check.py; X7: check_speed.sh).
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
sys.path[:0] = [str(ROOT / 'experiments/text_encoder'), str(ROOT / 'experiments/text_tokens'),
                str(ROOT / 'experiments/noise_scale'), str(HERE), '.']
from testlib import run  # noqa: E402
import text_store  # noqa: E402

text_store.install()
import motion_rep  # noqa: E402
from data_loaders.humanml.scripts.motion_process import recover_from_ric  # noqa: E402

DATA = Path('dataset/HumanML3D')
MEAN263, STD263 = np.load(DATA / 'Mean.npy'), np.load(DATA / 'Std.npy')
DEV = 'cuda'


def _clips(split, n, min_len=40, seed=0):
    ids = [l.strip() for l in open(DATA / f'{split}.txt')]
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.permutation(ids):
        p = DATA / 'new_joint_vecs' / f'{i}.npy'
        if p.exists():
            r = np.load(p)
            if len(r) >= min_len and np.isfinite(r).all():
                out.append(r[:196].astype(np.float32))
        if len(out) == n:
            break
    return out


def test_X1_gpu_conversion_matches_numpy():
    """Batched, padded GPU hml_to_xyz == per-clip CPU recover_from_ric on the valid frames."""
    clips = _clips('val', 20)
    T = max(len(c) for c in clips)
    batch = torch.zeros(len(clips), T, 263)
    for i, c in enumerate(clips):
        batch[i, :len(c)] = torch.from_numpy(c)
    xyz = motion_rep.hml_to_xyz(batch.to(DEV)).cpu()
    assert xyz.shape == (len(clips), T, 66), xyz.shape
    err = 0.0
    for i, c in enumerate(clips):
        ref = recover_from_ric(torch.from_numpy(c), 22).reshape(len(c), 66)
        err = max(err, float((xyz[i, :len(c)] - ref).abs().max()))
    assert err < 1e-5, err
    return f'20 val clips, max |GPU - CPU| = {err:.1e} m'


def test_X2_stats():
    """Normalise/denormalise exact; std shared per axis; stats match a recomputation on 10% of train."""
    norm = motion_rep.XyzNorm()
    assert norm.mean.shape == (66,) and norm.std.shape == (66,)
    s = norm.std.view(22, 3)
    assert torch.equal(s, s[:1].expand(22, 3)), 'std must be one value per axis'
    x = torch.randn(4, 50, 66) * 2
    rt = float((norm.denorm(norm.norm(x)) - x).abs().max())
    assert rt < 1e-5, rt
    # independent recomputation over the whole train split: per-clip CPU recover_from_ric, float64 running sums
    ids = [l.strip() for l in open(DATA / 'train.txt')]
    n, s1, s2 = 0, np.zeros(66), np.zeros(66)
    for i in ids:
        x = recover_from_ric(torch.from_numpy(np.load(DATA / 'new_joint_vecs' / f'{i}.npy')).float(), 22)
        x = x.reshape(-1, 66).double().numpy()
        n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + (x ** 2).sum(0)
    m = s1 / n
    var_feat = s2 / n - m ** 2                       # per-feature variance around the per-feature mean
    sd = np.sqrt(var_feat.reshape(22, 3).mean(0) * n / (n - 1))
    dm = float(np.abs(m - norm.mean.double().numpy()).max())
    ds = float((np.abs(sd - s[0].double().numpy()) / sd).max())
    assert dm < 1e-4 and ds < 1e-4, (dm, ds)
    return f'round trip {rt:.1e}; std per axis {[round(float(v), 3) for v in s[0]]} m; ' \
           f'independent full recompute: mean max |Δ| {dm:.1e} m, std max rel Δ {ds:.1e}'


if __name__ == '__main__':
    run(globals(), 'xyz')
