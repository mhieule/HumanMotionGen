"""Order checks for E005b (spec section 4): did event A happen before event B?

Joint positions as in experiments/visualize/checks.py (HumanML3D 22 joints, y up, metres, 20 fps). Every prompt
exists in both orders (A then B / B then A); a model that ignores order passes about half of the pair at best.
Each check needs BOTH events to happen and compares their timing; calibrate_order_checks.py measures the pass
rate on HumanML3D motions whose captions state the order (and on the reversed captions).
"""
import numpy as np
from scipy.signal import find_peaks

PELVIS, L_HIP, R_HIP, L_FOOT, R_FOOT = 0, 1, 2, 10, 11
L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 16, 17, 20, 21
FPS = 20


def speed(j):
    """Horizontal pelvis speed (m/s), smoothed over 0.25 s."""
    v = np.linalg.norm(np.diff(j[:, PELVIS][:, [0, 2]], axis=0), axis=1) * FPS
    v = np.convolve(v, np.ones(5) / 5, mode='same')
    return np.append(v, v[-1])


def standing_height(j):
    return float(np.percentile(j[:, PELVIS, 1], 90))


def centre(mask, min_frames=6):
    idx = np.flatnonzero(mask)
    return float(idx.mean()) if len(idx) >= min_frames else None


def jump_peaks(j):
    low = np.minimum(j[:, L_FOOT, 1], j[:, R_FOOT, 1])
    y = low - np.percentile(low, 5)
    return find_peaks(y, height=0.12, prominence=0.1, distance=6)[0]


def near(n, idx, r=8):
    m = np.zeros(n, bool)
    for i in idx:
        m[max(0, i - r): i + r + 1] = True
    return m


def walking(j):
    """Moving at walking speed on two feet: 0.5-1.9 m/s, pelvis near standing height, not mid-jump."""
    v = speed(j)
    up = j[:, PELVIS, 1] > 0.85 * standing_height(j)
    return (v > 0.5) & (v < 1.9) & up & ~near(len(j), jump_peaks(j))


def running(j):
    return (speed(j) > 2.0) & ~near(len(j), jump_peaks(j), 2)


def sitting(j):
    return j[:, PELVIS, 1] < 0.7 * standing_height(j)


def arm_up(j, side, margin=0.05):
    w, s = (L_WRIST, L_SHOULDER) if side == 'L' else (R_WRIST, R_SHOULDER)
    return j[:, w, 1] > j[:, s, 1] + margin


def speed_ratio(j):
    """Mean speed of the second half of the moving frames (> 0.4 m/s) over the first half, and the faster
    half's speed; None if it hardly moves."""
    v = speed(j)
    mv = np.flatnonzero(v > 0.4)
    if len(mv) < 20:
        return None, 0.0
    a, b = v[mv[: len(mv) // 2]].mean(), v[mv[len(mv) // 2:]].mean()
    return b / a, max(a, b)


def first(mask, min_run=3):
    """First frame of the first run of >= min_run True frames (None if none)."""
    run = 0
    for i, x in enumerate(mask):
        run = run + 1 if x else 0
        if run >= min_run:
            return i - min_run + 1
    return None


def facing_yaw(j):
    """Unwrapped body yaw (deg) from the hip + shoulder axes; same sign as checks.turn_deg (< 0 = left/CCW)."""
    across = (j[:, R_HIP] - j[:, L_HIP]) + (j[:, R_SHOULDER] - j[:, L_SHOULDER])
    fwd = np.stack([across[:, 2], -across[:, 0]], 1)        # rotate the right-pointing axis by -90 deg in (x, z)
    yaw = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
    yaw = np.convolve(yaw, np.ones(5) / 5, mode='same')
    return np.degrees(yaw - yaw[2])


def turn_sequence(j, thr=45):
    """Signs of successive turns of >= thr deg in facing ('L' / 'R'), e.g. ['L', 'R']."""
    y = facing_yaw(j)[2:-2]
    out, ref = [], y[0]
    for v in y:
        d = v - ref
        if abs(d) >= thr:
            s = 'L' if d < 0 else 'R'
            if not out or out[-1] != s:
                out.append(s)
            ref = v
        elif out and ((out[-1] == 'L' and v < ref) or (out[-1] == 'R' and v > ref)):
            ref = v                                          # follow the current turn to its extreme
    return out


def before(a, b, margin=4):
    return a is not None and b is not None and a + margin < b


ORDER_CHECKS = {
    'walk_sit': ('walking centre before sitting centre', lambda j: before(centre(walking(j)), centre(sitting(j)))),
    'sit_walk': ('sitting centre before walking centre', lambda j: before(centre(sitting(j)), centre(walking(j)))),
    'jump_walk': ('jumps before walking centre', lambda j: before(centre(near(len(j), jump_peaks(j), 0), 1),
                                                                  centre(walking(j)))),
    'walk_jump': ('walking centre before jumps', lambda j: before(centre(walking(j)),
                                                                  centre(near(len(j), jump_peaks(j), 0), 1))),
    'larm_rarm': ('left arm up first, right arm up later', lambda j: before(first(arm_up(j, 'L')), first(arm_up(j, 'R')))),
    'rarm_larm': ('right arm up first, left arm up later', lambda j: before(first(arm_up(j, 'R')), first(arm_up(j, 'L')))),
    'walk_run': ('speeds up: 2nd half of the movement ≥ 1.3× faster, faster half > 1.6 m/s',
                 lambda j: (lambda r, f: r is not None and r >= 1.3 and f > 1.6)(*speed_ratio(j))),
    'run_walk': ('slows down: 1st half of the movement ≥ 1.3× faster, faster half > 1.6 m/s',
                 lambda j: (lambda r, f: r is not None and r <= 1 / 1.3 and f > 1.6)(*speed_ratio(j))),
    'wave_walk': ('right hand at/above shoulder (wave) before walking centre',
                  lambda j: before(centre(arm_up(j, 'R', 0.0)), centre(walking(j)))),
    'walk_wave': ('walking centre before right hand at/above shoulder (wave)',
                  lambda j: before(centre(walking(j)), centre(arm_up(j, 'R', 0.0)))),
    'left_right': ('turns left (≥ 45°) first, then right', lambda j: turn_sequence(j)[:2] == ['L', 'R']),
    'right_left': ('turns right (≥ 45°) first, then left', lambda j: turn_sequence(j)[:2] == ['R', 'L']),
}


def run_order_check(key, j):
    return bool(ORDER_CHECKS[key][1](np.asarray(j, dtype=np.float32)))
