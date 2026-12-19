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


def _ik_one(joints):
    return xyz_to_hml(joints)


# ---------------------------------------------------------------- diffusion wrapper
_POOL = None


def _pool():
    """Persistent CPU pool for IK. fork, not spawn: spawn re-runs the caller's main script in every worker, and
    eval_tier0.py parses required arguments at import, so spawned workers die and the pool respawns them forever.
    Forked workers never touch CUDA (as PyTorch's DataLoader workers under a CUDA parent)."""
    global _POOL
    if _POOL is None:
        n = int(os.environ.get('E007_IK_WORKERS', min(8, os.cpu_count() or 1)))
        _POOL = mproc.get_context('fork').Pool(n, initializer=setup_process_file) if n > 1 else False
    return _POOL


def xyz_diffusion(diffusion, xyz_norm=None):
    """Wrap one (possibly noise-scaled) diffusion object for --motion_rep xyz (instance attributes only)."""
    xyz_norm = xyz_norm or XyzNorm()
    m263 = torch.from_numpy(np.load(MDM / 'dataset/HumanML3D/Mean.npy')).float()
    s263 = torch.from_numpy(np.load(MDM / 'dataset/HumanML3D/Std.npy')).float()
    inner_losses, inner_p, inner_ddim = diffusion.training_losses, diffusion.p_sample_loop, diffusion.ddim_sample_loop

    def encode(x263):
        """normalised 263-D [B, 263, 1, T] -> normalised XYZ [B, 66, 1, T]."""
        raw = x263.squeeze(2).permute(0, 2, 1) * s263.to(x263.device) + m263.to(x263.device)
        return xyz_norm.norm(hml_to_xyz(raw)).permute(0, 2, 1).unsqueeze(2).contiguous()

    def decode(xn, lengths):
        """normalised XYZ [B, 66, 1, T] -> normalised 263-D [B, 263, 1, T] (IK on valid frames, zero padded).
        Appends the raw joints of every sample to diffusion.raw_xyz; failed samples -> zeros, counted."""
        B, _, _, T = xn.shape
        joints = xyz_norm.denorm(xn.squeeze(2).permute(0, 2, 1).float()).view(B, T, N_JOINTS, 3).cpu().numpy()
        lengths = [int(l) for l in lengths]
        parts = [np.ascontiguousarray(joints[i, :lengths[i]]) for i in range(B)]
        pool = _pool()
        # bounded wait: a dead worker would otherwise hang the evaluation forever (10 min >> ~0.1 s per batch)
        res = pool.map_async(_ik_one, parts, chunksize=max(1, B // 32)).get(timeout=600) if pool \
            else [_ik_one(p) for p in parts]
        out = torch.zeros(B, T, 263)
        for i, v in enumerate(res):
            diffusion.raw_xyz.append(parts[i].astype(np.float32))
            if v is None:
                diffusion.ik_failures += 1
                continue
            out[i, :lengths[i]] = (torch.from_numpy(v) - m263) / s263
        return out.permute(0, 2, 1).unsqueeze(2).to(xn.device)

    def training_losses(model, x_start, t, model_kwargs=None, noise=None, dataset=None):
        assert not any(getattr(diffusion, k) for k in ('lambda_rcxyz', 'lambda_vel', 'lambda_vel_rcxyz', 'lambda_fc',
                                                          'lambda_root_vel', 'lambda_target_loc')), \
            'geometric losses assume the 263-D layout; not supported with --motion_rep xyz'
        assert x_start.shape[1] == 263, x_start.shape
        if noise is not None and noise.shape[1] == 263:   # val_loss.py's fixed noise: keep it fixed, use 66 channels
            noise = noise[:, :N_FEAT].contiguous()
        return inner_losses(model, encode(x_start), t, model_kwargs=model_kwargs, noise=noise, dataset=dataset)

    def sampler(inner):
        def loop(model, shape, *args, **kw):
            assert not args, 'pass sampler options by keyword'
            assert kw.get('clip_denoised') is False and kw.get('denoised_fn') is None, 'pass clip_denoised=False'
            assert kw.get('init_image') is None and not kw.get('skip_timesteps'), 'editing not supported'
            assert kw.get('dump_steps') is None, 'dump_steps not supported with --motion_rep xyz'
            assert kw.get('noise') is None, 'initial noise would be in XYZ space; not supported'
            assert shape[1] in (263, N_FEAT), shape
            y = (kw.get('model_kwargs') or {}).get('y', {})
            B, T = shape[0], shape[-1]
            if 'lengths' in y:
                lengths = y['lengths'].tolist() if torch.is_tensor(y['lengths']) else list(y['lengths'])
            elif 'mask' in y:
                lengths = y['mask'].reshape(B, -1).sum(1).tolist()
            else:
                lengths = [T] * B
            xn = inner(model, (B, N_FEAT) + tuple(shape[2:]), **kw)
            return decode(xn, lengths)
        return loop

    diffusion.training_losses = training_losses
    diffusion.p_sample_loop = sampler(inner_p)
    diffusion.ddim_sample_loop = sampler(inner_ddim)
    diffusion.encode, diffusion.decode = encode, decode
    diffusion.motion_rep = 'xyz'
    diffusion.raw_xyz = []
    diffusion.ik_failures = 0
    return diffusion


def install():
    """Called by text_store.install() after noise_scale.install(); idempotent."""
    global _installed
    if _installed:
        return
    import utils.parser_util as parser_util
    import utils.model_util as model_util
    from model.mdm import MDM as MDMModel

    stock_add_model_options = parser_util.add_model_options

    def add_model_options(parser):
        stock_add_model_options(parser)
        group = next(g for g in parser._action_groups if g.title == 'model')
        group.add_argument('--motion_rep', default='hml', choices=['hml', 'xyz'],
                           help='E007: hml = 263-D features (stock); xyz = the network sees normalised global joint '
                                'positions (22x3), converted from/to 263-D at the diffusion boundary')

    parser_util.add_model_options = add_model_options

    stock_get_model_args = model_util.get_model_args

    def get_model_args(args, data):
        out = stock_get_model_args(args, data)
        rep = getattr(args, 'motion_rep', 'hml')
        if rep == 'xyz':
            assert out['njoints'] == 263, 'xyz is defined for HumanML3D only'
            out['njoints'] = N_FEAT
            out['motion_rep'] = rep
        return out

    model_util.get_model_args = get_model_args

    stock_create = model_util.create_gaussian_diffusion   # the noise-scale wrapper

    def create_gaussian_diffusion(args):
        d = stock_create(args)
        return xyz_diffusion(d) if getattr(args, 'motion_rep', 'hml') == 'xyz' else d

    model_util.create_gaussian_diffusion = create_gaussian_diffusion

    stock_init = MDMModel.__init__

    def __init__(self, *args, motion_rep='hml', **kwargs):
        stock_init(self, *args, **kwargs)
        if motion_rep == 'xyz':
            self.register_buffer('motion_rep_xyz', torch.tensor(1.0))

    MDMModel.__init__ = __init__
    _installed = True
