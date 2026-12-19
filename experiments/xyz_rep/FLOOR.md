# E007-0 (via the E007 sampling path): cost of the 263-D → joints → 263-D conversion on the 263-D evaluator

Generated 2026-12-19 01:51 by `experiments/noise_scale/roundtrip_check.py`. Test split, 4648 eval entries (clips and text segments), 3 passes of the eval loader (batch 32), original and converted motions with the same crops and captions. 0 conversions failed (original kept).

| | original | converted |
|---|---|---|
| FID vs original motions (same crops) | 0 | 0.0004 |
| FID, original vs original with other crops (noise floor) | 0.0016 | |
| R@1 / R@3 | 0.511 / 0.799 | 0.512 / 0.799 |
| MM-Dist | 2.970 | 2.970 |
| mean embedding shift / embedding norm | | 0.063 / 11.51 |

Pairing check (same seed twice, max embedding difference): 0.00e+00.

**Feature error of the conversion** (mean |Δ| in units of the dataset Std, per block; the evaluator ignores the foot contacts):

| block | error |
|---|---|
| root (4) | 0.0140 |
| local positions (63) | 0.0045 |
| 6D rotations (126) | 0.0104 |
| velocities (66) | 0.0032 |
| foot contacts (4) | 0.0002 |

**Physics of real test motions** (reference for the new metrics):

| | jerk m/s³ | foot slide cm/s | floating % | bone error cm |
|---|---|---|---|---|
| real | 48.442 | 4.767 | 8.240 | 0.002 |
| real, converted | 55.088 | 4.847 | 8.152 | 0.004 |

Reading: E007 (XYZ) can be judged on the 263-D evaluator if the converted FID is small next to the differences we care about (E005d window FID 0.309; decisions hinge on ~0.03–0.05). Subtract nothing; report it as the floor next to every E007 number.
