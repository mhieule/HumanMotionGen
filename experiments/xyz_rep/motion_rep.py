"""Motion representation option for MDM (E007; spec docs/superpowers/specs/2026-12-19-e007-xyz-representation-design.md).

Installed by experiments/text_encoder/text_store.install() after --noise_scale, so every entry script that supports
E005-E006 also gets one more model option:

    --motion_rep hml   stock MDM, 263-D HumanML3D features (default; byte for byte unchanged)
    --motion_rep xyz   the network sees normalised global joint positions [T, 22*3]

With xyz the data loader and every caller keep working in normalised 263-D. The diffusion object is wrapped
(outside the noise-scale wrapper):
    training:  263-D batch -> denormalise -> recover_from_ric (GPU) -> XYZ -> normalise (XyzNorm) -> inner loss
    sampling:  the caller's shape (B, 263, 1, T) becomes (B, 66, 1, T); the inner loop (incl. x noise_scale) returns
               normalised XYZ -> denormalise -> HumanML3D's process_file (uniform skeleton, floor, face Z+, IK) on the
               valid frames, in a CPU process pool -> normalised 263-D (B, 263, 1, T), zero padded.
process_file forces correct bone lengths, so the raw joints (before IK) of every sample are appended to
diffusion.raw_xyz (list of [len, 22, 3] float32 arrays, metres); readers compute raw physics and clear it.
Samples whose IK fails (or is not finite) come back as zeros and are counted in diffusion.ik_failures.
"""
import json
import multiprocessing as mproc
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MDM = ROOT / 'baselines/mdm'
XYZ_DIR = ROOT / 'mdm_assets/xyz'
N_JOINTS = 22
N_FEAT = N_JOINTS * 3
FEET_THRE = 0.002
_installed = False


# ---------------------------------------------------------------- conversion
def hml_to_xyz(raw):
    """Denormalised 263-D [..., T, 263] -> global joint positions [..., T, 66] (metres), any device, batched.
    recover_from_ric integrates the root causally, so zero padding after a clip does not change its frames."""
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    j = recover_from_ric(raw.float(), N_JOINTS)
    return j.reshape(*j.shape[:-2], N_FEAT)


def setup_process_file():
    """motion_process.process_file reads module globals that its own __main__ sets; set them the same way
    (target skeleton: HumanML3D's reference clip 000021). Also the process-pool initializer."""
    import sys
    if str(MDM) not in sys.path:
        sys.path.insert(0, str(MDM))
    torch.set_num_threads(1)
    import data_loaders.humanml.scripts.motion_process as mp
    from data_loaders.humanml.common.skeleton import Skeleton
    from data_loaders.humanml.utils.paramUtil import t2m_raw_offsets, t2m_kinematic_chain
    mp.l_idx1, mp.l_idx2 = 5, 8
    mp.fid_r, mp.fid_l = [8, 11], [7, 10]
    mp.face_joint_indx = [2, 1, 17, 16]
    mp.n_raw_offsets = torch.from_numpy(t2m_raw_offsets)
    mp.kinematic_chain = t2m_kinematic_chain
    ex = torch.from_numpy(np.load(MDM / 'dataset/HumanML3D/new_joints/000021.npy'))
    mp.tgt_offsets = Skeleton(mp.n_raw_offsets, mp.kinematic_chain, 'cpu').get_offsets_joints(ex[0])


def xyz_to_hml(joints):
    """Joint positions [T, 22, 3] (metres) -> denormalised 263-D [T, 263] via process_file (last frame repeated,
    process_file returns one frame fewer). None if IK fails or the result is not finite."""
    import warnings
    import data_loaders.humanml.scripts.motion_process as mp
    if getattr(mp, 'tgt_offsets', None) is None:
        setup_process_file()
    try:
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            v = mp.process_file(np.asarray(joints, dtype=np.float32).copy(), FEET_THRE)[0]
        v = np.concatenate([v, v[-1:]], 0).astype(np.float32)
    except Exception:  # noqa: BLE001  (degenerate motions at early checkpoints)
        return None
    if v.shape != (len(joints), 263) or not np.isfinite(v).all():
        return None
    return v


class XyzNorm:
    """Per-feature mean [66], one std per axis repeated per joint [66] (train split; build_stats.py)."""

    def __init__(self, path=XYZ_DIR):
        self.mean = torch.from_numpy(np.load(Path(path) / 'Mean.npy')).float()
        self.std = torch.from_numpy(np.load(Path(path) / 'Std.npy')).float()

    def norm(self, x):
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def denorm(self, x):
        return x * self.std.to(x.device) + self.mean.to(x.device)
