"""E007 check X3: the conversion floor through E007's own sampling path (spec section 4).

Same measurement as E006-0 (experiments/noise_scale/roundtrip_check.py, whose code is reused), but every real test
motion goes 263-D -> XYZ (hml_to_xyz) -> normalised XYZ (XyzNorm) -> the wrapper's decode() (pooled IK) -> 263-D,
i.e. exactly what a generated XYZ motion goes through before the evaluator. PASS if FID(converted vs original)
< 0.002 and |delta R@3| < 0.005 (E006-0: 0.0004 and 0.000). Run from baselines/mdm (~20 min):
    .venv/bin/python ../../experiments/xyz_rep/floor_check.py
Writes save/E007_0_floor/result.json, experiments/xyz_rep/FLOOR.md and gate xyz.X3_floor.
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'experiments/text_encoder'), str(ROOT / 'experiments/text_tokens'),
                str(ROOT / 'experiments/noise_scale'), str(HERE), '.']
import text_store  # noqa: E402

text_store.install()
import motion_rep  # noqa: E402
import roundtrip_check as rc  # noqa: E402
from utils.model_util import create_gaussian_diffusion  # noqa: E402

OUT = Path('save/E007_0_floor')
MD = HERE / 'FLOOR.md'


def main():
    args = {**json.loads((ROOT / 'mdm_assets/save/E006_noise_scale5/args.json').read_text()), 'motion_rep': 'xyz'}
    d = create_gaussian_diffusion(SimpleNamespace(**args))
    norm = motion_rep.XyzNorm()
    m263 = np.load('dataset/HumanML3D/Mean.npy'); s263 = np.load('dataset/HumanML3D/Std.npy')

    def wrapper_roundtrip(raw):
        z = norm.norm(motion_rep.hml_to_xyz(torch.from_numpy(raw).float()))      # [T, 66]
        out = d.decode(z.T[None, :, None, :].contiguous(), [len(raw)])          # [1, 263, 1, T] normalised
        d.raw_xyz.clear()
        if d.ik_failures:
            raise RuntimeError('IK failed')
        return (out[0, :, 0].T.cpu().numpy() * s263 + m263).astype(raw.dtype)

    rc.roundtrip = wrapper_roundtrip
    stock_md = rc.write_md
    rc.write_md = lambda res, path: stock_md(res, MD)
    sys.argv = [sys.argv[0], '--out', str(OUT)]
    rc.main()
    res = json.loads((OUT / 'result.json').read_text())
    R = res['rep']
    f = float(np.mean([r['fid_converted_vs_original'] for r in R]))
    dr3 = float(np.mean([r['r_precision_converted'][2] - r['r_precision_original'][2] for r in R]))
    ok = f < 0.002 and abs(dr3) < 0.005 and not res['failed']
    text = MD.read_text().replace('# E006-0:', '# E007-0 (via the E007 sampling path):', 1)
    MD.write_text(text)
    g = ROOT / 'mdm_assets/text_store/gates.json'
    gates = json.loads(g.read_text())
    gates['xyz.X3_floor'] = dict(passed=ok, at=time.strftime('%Y-%m-%d %H:%M:%S'),
                                 detail=f'FID converted vs original {f:.5f}, delta R@3 {dr3:+.4f}, '
                                        f'{len(res["failed"])} failed conversions')
    g.write_text(json.dumps(gates, indent=1))
    print('X3:', 'PASS' if ok else 'FAIL', gates['xyz.X3_floor']['detail'])
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
