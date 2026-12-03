"""Per-prompt pass/fail checks on generated joint positions (HumanML3D 22 joints, y up, metres, 20 fps).

Each check tests the one thing its prompt is about (direction, count, which limb, getting up, ...),
with thresholds calibrated so every ground-truth test motion passes. They are deliberately simple:
a pass means "the measurable part of the prompt happened", not "the motion is good".
Prompts without a reliable measurement (violin, sad, juggle, figure eight, jump-over: even its GT
only comes back a quarter of the way, and turning on the spot is hard to separate from noise) have no check; use TMR
and the videos for those.
"""
import numpy as np
from scipy.signal import find_peaks

PELVIS, L_ANKLE, R_ANKLE, L_FOOT, R_FOOT, NECK, HEAD = 0, 7, 8, 10, 11, 12, 15
L_SHOULDER, R_SHOULDER, L_ELBOW, L_WRIST, R_WRIST = 16, 17, 18, 20, 21


def turn_deg(j):
    """Accumulated turning of the walking direction while moving (deg); < 0 = counterclockwise."""
    root = j[:, PELVIS][:, [0, 2]]
    step = np.diff(root, axis=0)
    moving = np.linalg.norm(step, axis=1)[:-1] * 20 > 0.2
    heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    return float(np.degrees(np.diff(heading)[moving].sum()))


def n_jumps(j):
    low = np.minimum(j[:, L_FOOT, 1], j[:, R_FOOT, 1])
    y = low - np.percentile(low, 5)
    return len(find_peaks(y, height=0.12, prominence=0.1, distance=6)[0])


def n_squats(j):
    return len(find_peaks(-j[:, PELVIS, 1], prominence=0.15)[0])


def rise(j, joint):
    return float(j[:, joint, 1].max() - j[:, joint, 1].min())


def inverted_frames(j):
    return int((j[:, HEAD, 1] < j[:, PELVIS, 1]).sum())


def heading_reversal_deg(j):
    """Angle between the travel direction in the first and the last third of the motion."""
    root = j[:, PELVIS][:, [0, 2]]
    t = len(root) // 3
    a, b = root[t] - root[0], root[-1] - root[-1 - t]
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 0.3:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def torso_tilt(j):
    v = j[:, NECK] - j[:, PELVIS]
    return np.degrees(np.arccos(np.clip(v[:, 1] / np.linalg.norm(v, axis=1), -1, 1)))


def standing_height(j):
    return float(np.percentile(j[:, PELVIS, 1], 90))


CHECKS = {
    'jjack': ('jumps, both hands above the head',
              lambda j: n_jumps(j) >= 1 and bool(((j[:, L_WRIST, 1] > j[:, HEAD, 1]) &
                                                  (j[:, R_WRIST, 1] > j[:, HEAD, 1])).any())),
    'ccw': ('turns ≥ 180° counterclockwise', lambda j: turn_deg(j) <= -180),
    'lefthand': ('left wrist above shoulder, right hand stays down',
                 lambda j: (j[:, L_WRIST, 1] > j[:, L_SHOULDER, 1]).sum() >= 10 and
                 bool((j[:, R_WRIST, 1] < j[:, R_SHOULDER, 1]).all())),
    'squat3': ('exactly 3 deep squats', lambda j: n_squats(j) == 3),
    'sitstand': ('sits (pelvis < 65% of standing), ends standing',
                 lambda j: j[:, PELVIS, 1].min() < 0.65 * standing_height(j) and
                 j[-1, PELVIS, 1] > 0.8 * standing_height(j)),
    'crawl': ('on the floor (pelvis < 0.6 m), ends standing (> 0.85 m)',
              lambda j: j[:, PELVIS, 1].min() < 0.6 and j[-1, PELVIS, 1] > 0.85),
    'stairs': ('goes up ≥ 0.5 m and back down',
               lambda j: j[:, PELVIS, 1].max() - j[0, PELVIS, 1] > 0.5 and
               j[:, PELVIS, 1].max() - j[-1, PELVIS, 1] > 0.5),
    'zombie': ('arms raised to shoulder height > 50% of the time',
               lambda j: ((j[:, L_WRIST, 1] > j[:, L_SHOULDER, 1] - 0.15) &
                          (j[:, R_WRIST, 1] > j[:, R_SHOULDER, 1] - 0.15)).mean() > 0.5),
    'swim': ('body horizontal (> 60°) > 50% of the time', lambda j: (torso_tilt(j) > 60).mean() > 0.5),
    'kickpunch': ('kicks with the right leg (right ankle rises > 0.4 m, more than the left)',
                  lambda j: rise(j, R_ANKLE) > 0.4 and rise(j, R_ANKLE) > rise(j, L_ANKLE)),
    'jump3walk': ('exactly 3 jumps', lambda j: n_jumps(j) == 3),
    'cartwheel': ('goes upside down (≥ 5 frames)', lambda j: inverted_frames(j) >= 5),
    'backflip': ('goes upside down (≥ 5 frames)', lambda j: inverted_frames(j) >= 5),
}


def run_check(key, j):
    return bool(CHECKS[key][1](np.asarray(j, dtype=np.float32))) if key in CHECKS else None
