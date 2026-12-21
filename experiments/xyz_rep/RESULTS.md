# E007: absolute XYZ joint positions (s = 5) vs E006 and E005d — final

Generated 2026-12-19 21:27 by `experiments/xyz_rep/compare.py`; design: `docs/superpowers/specs/2026-12-19-e007-xyz-representation-design.md`. Same text path (Qwen PCA-512 vector + tokens via cross-attention), seed and data order as E006; the network sees normalised global joint positions (22 × 3) instead of 263-D, with s = 5. Evaluator numbers (FID, R-precision, MM-Dist, TMR, physics) are of the motion after HumanML3D's IK, which retargets onto the standard skeleton (conversion floor: FID 0.0004); "raw joints" rows are the network's own joints. One seed per run. Checks: 18 + 12 order prompts × seeds 0–9 every 5k, same noise in all runs.

![E007 vs E006](plots/compare_e006.png)

## Representation effect: E007 vs E006 (both s = 5)

**Checks 170k–200k** (7 checkpoints, paired per sample):

| | E006 (263-D, s=5) | E007 (XYZ, s=5) | Δ [95% CI] | |
|---|---|---|---|---|
| 18-prompt checks, pooled | 78% | 82% | +4.7% [+2.1%, +7.4%] | better |
| order checks, pooled | 83% | 65% | -18.7% [-22.0%, -15.4%] | worse |
| TMR sim, 18 prompts | 0.707 | 0.679 | -0.029 [-0.036, -0.021] | worse |
| TMR sim, order prompts | 0.640 | 0.523 | -0.118 [-0.130, -0.105] | worse |
| Jerk m/s³ (checks) | 76.734 | 98.483 | +21.749 [+16.823, +26.842] | worse |
| Foot slide cm/s (checks) | 8.372 | 19.851 | +11.480 [+11.063, +11.907] | worse |
| Bone-length error cm (checks) | 0.472 | 0.032 | -0.439 [-0.454, -0.425] | better |
| Jerk m/s³ (checks, raw joints) | 76.734 | 65.508 | -11.226 [-14.158, -8.427] | better |
| Foot slide cm/s (checks, raw joints) | 8.805 | 17.549 | +8.744 [+8.436, +9.056] | worse |
| Bone-length error cm (checks, raw joints) | 0.472 | 1.423 | +0.951 [+0.926, +0.978] | worse |

**Benchmark, window 170k–200k** (val, EMA, CFG 2.5; 4 checkpoints × 3 reps; E007 after IK, conversion floor FID 0.0004):

| Metric | E006 (263-D, s=5) | E007 (XYZ, s=5) | Δ E007−E006 [95% CI] | |
|---|---|---|---|---|
| FID | 0.253 | 0.665 | +0.412 [+0.383, +0.439] | worse |
| R@1 | 0.549 | 0.459 | -0.089 [-0.097, -0.082] | worse |
| R@3 | 0.826 | 0.771 | -0.056 [-0.062, -0.049] | worse |
| MM-Dist | 2.769 | 3.231 | +0.463 [+0.445, +0.482] | worse |
| Diversity | 10.203 | 9.934 | -0.269 [-0.395, -0.137] | worse |
| TMR sim | 0.574 | 0.487 | -0.086 [-0.090, -0.083] | worse |
| Foot slide cm/s | 8.118 | 15.796 | +7.678 [+7.549, +7.805] | worse |
| Jerk m/s³ | 46.994 | 50.660 | +3.666 [+2.483, +4.944] | worse |
| Floating % | 7.143 | 28.133 | +20.990 [+20.540, +21.464] | worse |
| Foot slide cm/s, raw joints | 8.118 | 14.448 | +6.330 [+6.229, +6.436] | worse |
| Jerk m/s³, raw joints | 46.994 | 38.393 | -8.601 [-9.425, -7.762] | better |
| Floating %, raw joints | 7.143 | 10.645 | +3.502 [+3.156, +3.844] | worse |
| Bone-length error cm, raw joints | 0.389 | 1.046 | +0.657 [+0.649, +0.666] | worse |

**Test split at 200k** (EMA, 20 reps):

| Metric | E006 (263-D, s=5) | E007 (XYZ, s=5) | Δ [95% CI] |
|---|---|---|---|
| FID | 0.241 | 0.740 | +0.499 [+0.447, +0.551] |
| R@1 | 0.551 | 0.480 | -0.071 [-0.079, -0.063] |
| R@3 | 0.836 | 0.773 | -0.063 [-0.071, -0.055] |
| MM-Dist | 2.795 | 3.245 | +0.450 [+0.422, +0.477] |
| Diversity | 9.805 | 9.569 | -0.235 [-0.350, -0.119] |
| TMR sim | 0.567 | 0.482 | -0.085 [-0.089, -0.081] |
| Foot slide cm/s | 8.258 | 16.069 | +7.811 [+7.667, +7.966] |
| Jerk m/s³ | 47.303 | 49.377 | +2.074 [+0.891, +3.186] |
| Floating % | 6.624 | 27.523 | +20.899 [+20.467, +21.323] |
| Foot slide cm/s, raw joints | 8.258 | 14.582 | +6.323 [+6.189, +6.466] |
| Jerk m/s³, raw joints | 47.303 | 38.590 | -8.712 [-9.679, -7.735] |
| Floating %, raw joints | 6.624 | 11.189 | +4.565 [+4.236, +4.899] |
| Bone-length error cm, raw joints | 0.385 | 1.050 | +0.666 [+0.656, +0.676] |

## Decision: E007 vs E005d (current default)

**Checks 170k–200k** (7 checkpoints, paired per sample):

| | E005d (263-D, s=1) | E007 (XYZ, s=5) | Δ [95% CI] | |
|---|---|---|---|---|
| 18-prompt checks, pooled | 70% | 82% | +12.4% [+9.7%, +15.3%] | better |
| order checks, pooled | 75% | 65% | -10.1% [-13.7%, -6.3%] | worse |
| TMR sim, 18 prompts | 0.717 | 0.679 | -0.039 [-0.046, -0.031] | worse |
| TMR sim, order prompts | 0.602 | 0.523 | -0.080 [-0.092, -0.068] | worse |
| Jerk m/s³ (checks) | 99.055 | 98.483 | -0.572 [-7.288, +6.043] | ≈ |
| Foot slide cm/s (checks) | 8.558 | 19.839 | +11.281 [+10.866, +11.721] | worse |
| Bone-length error cm (checks) | 0.466 | 0.032 | -0.434 [-0.455, -0.413] | better |
| Jerk m/s³ (checks, raw joints) | 99.055 | 65.508 | -33.547 [-39.182, -28.070] | better |
| Foot slide cm/s (checks, raw joints) | 9.196 | 17.551 | +8.355 [+8.008, +8.691] | worse |
| Bone-length error cm (checks, raw joints) | 0.466 | 1.423 | +0.957 [+0.932, +0.984] | worse |

**Benchmark, window 170k–200k** (val, EMA, CFG 2.5; 4 checkpoints × 3 reps; E007 after IK, conversion floor FID 0.0004):

| Metric | E005d (263-D, s=1) | E007 (XYZ, s=5) | Δ E007−E005d [95% CI] | |
|---|---|---|---|---|
| FID | 0.309 | 0.665 | +0.356 [+0.331, +0.382] | worse |
| R@1 | 0.550 | 0.459 | -0.090 [-0.100, -0.081] | worse |
| R@3 | 0.845 | 0.771 | -0.074 [-0.081, -0.066] | worse |
| MM-Dist | 2.732 | 3.231 | +0.499 [+0.477, +0.521] | worse |
| Diversity | 10.359 | 9.934 | -0.425 [-0.542, -0.303] | worse |
| TMR sim | 0.558 | 0.487 | -0.071 [-0.075, -0.067] | worse |
| Foot slide cm/s | 7.146 | 15.796 | +8.650 [+8.521, +8.781] | worse |
| Jerk m/s³ | 49.831 | 50.660 | +0.829 [-0.431, +2.081] | ≈ |
| Floating % | 7.586 | 28.133 | +20.547 [+20.115, +21.004] | worse |
| Foot slide cm/s, raw joints | 7.146 | 14.448 | +7.302 [+7.199, +7.408] | worse |
| Jerk m/s³, raw joints | 49.831 | 38.393 | -11.438 [-12.288, -10.619] | better |
| Floating %, raw joints | 7.586 | 10.645 | +3.059 [+2.749, +3.372] | worse |

**Test split at 200k** (EMA, 20 reps):

| Metric | E005d (263-D, s=1) | E007 (XYZ, s=5) | Δ [95% CI] |
|---|---|---|---|
| FID | 0.388 | 0.740 | +0.352 [+0.298, +0.405] |
| R@1 | 0.555 | 0.480 | -0.075 [-0.084, -0.067] |
| R@3 | 0.835 | 0.773 | -0.062 [-0.070, -0.054] |
| MM-Dist | 2.786 | 3.245 | +0.459 [+0.425, +0.493] |
| Diversity | 9.988 | 9.569 | -0.419 [-0.531, -0.306] |
| TMR sim | 0.549 | 0.482 | -0.067 [-0.071, -0.063] |
| Foot slide cm/s | 7.237 | 16.069 | +8.832 [+8.682, +8.982] |
| Jerk m/s³ | 49.284 | 49.377 | +0.093 [-1.028, +1.252] |
| Floating % | 6.849 | 27.523 | +20.673 [+20.242, +21.107] |
| Foot slide cm/s, raw joints | 7.237 | 14.582 | +7.344 [+7.209, +7.490] |
| Jerk m/s³, raw joints | 49.284 | 38.590 | -10.694 [-11.638, -9.721] |
| Floating %, raw joints | 6.849 | 11.189 | +4.339 [+4.013, +4.694] |

## Predictions (written before the run) and what happened

- vs E006: FID lower (target ≤ 0.23; E006 0.253): E007 0.665, +0.412 [+0.383, +0.439] → worse
- vs E006: R@3 about equal: -0.056 [-0.062, -0.049] → worse; TMR about equal: -0.086 [-0.090, -0.083] → worse
- Raw bone-length error > 0 but < 1 cm: E007 1.046 cm
- Jerk about equal to E006: +3.666 [+2.483, +4.944] → worse
- Foot sliding about equal to E006 or worse (main risk): +7.678 [+7.549, +7.805] → worse
- Checks about equal to E006 (±5 points): prompts +4.7% [+2.1%, +7.4%], order -18.7% [-22.0%, -15.4%]

**Decision rule** (vs E005d; adopt XYZ + s=5 only if clearly better on FID, R@3 or TMR beyond the CI and nothing worse beyond its CI, incl. the pooled checks, jerk and foot sliding): **keep E005d** (clearly better: no; worse: FID, R@3, TMR, foot sliding, order checks, foot sliding (checks)).

## Checks at every 5k step (E007 vs E006; bone = after IK)

| step | prompt checks E006 | E007 | order checks E006 | E007 | TMR (prompts) E006 | E007 | jerk E006 | E007 | bone cm E006 | E007 |
|---|---|---|---|---|---|---|---|---|---|---|
| 5k | 15% | 23% | 0% | 17% | 0.115 | 0.046 | 68 | 123 | 14.88 | 0.01 |
| 10k | 18% | 32% | 0% | 0% | 0.287 | 0.074 | 18 | 56 | 8.11 | 0.01 |
| 15k | 20% | 23% | 5% | 12% | 0.309 | 0.092 | 12 | 37 | 5.12 | 0.01 |
| 20k | 28% | 57% | 8% | 24% | 0.356 | 0.150 | 15 | 55 | 3.59 | 0.02 |
| 25k | 45% | 62% | 13% | 31% | 0.495 | 0.243 | 30 | 90 | 2.54 | 0.03 |
| 30k | 60% | 68% | 26% | 38% | 0.611 | 0.311 | 55 | 109 | 1.81 | 0.03 |
| 35k | 71% | 69% | 34% | 43% | 0.667 | 0.371 | 72 | 151 | 1.32 | 0.04 |
| 40k | 73% | 75% | 42% | 46% | 0.686 | 0.448 | 83 | 154 | 1.03 | 0.04 |
| 45k | 71% | 80% | 53% | 54% | 0.691 | 0.506 | 92 | 150 | 0.87 | 0.03 |
| 50k | 72% | 75% | 62% | 54% | 0.687 | 0.536 | 97 | 152 | 0.78 | 0.03 |
| 55k | 72% | 81% | 62% | 59% | 0.695 | 0.561 | 98 | 147 | 0.71 | 0.03 |
| 60k | 72% | 79% | 64% | 62% | 0.694 | 0.575 | 102 | 154 | 0.67 | 0.03 |
| 65k | 75% | 78% | 65% | 58% | 0.698 | 0.583 | 105 | 144 | 0.66 | 0.03 |
| 70k | 74% | 79% | 68% | 61% | 0.698 | 0.591 | 105 | 130 | 0.65 | 0.03 |
| 75k | 72% | 75% | 72% | 63% | 0.700 | 0.591 | 111 | 134 | 0.62 | 0.03 |
| 80k | 73% | 75% | 72% | 63% | 0.699 | 0.594 | 106 | 127 | 0.59 | 0.03 |
| 85k | 73% | 78% | 79% | 64% | 0.705 | 0.598 | 104 | 135 | 0.59 | 0.03 |
| 90k | 71% | 75% | 81% | 64% | 0.702 | 0.610 | 99 | 122 | 0.58 | 0.03 |
| 95k | 74% | 75% | 81% | 64% | 0.709 | 0.610 | 90 | 119 | 0.55 | 0.03 |
| 100k | 75% | 74% | 82% | 68% | 0.706 | 0.613 | 88 | 109 | 0.54 | 0.03 |
| 105k | 75% | 75% | 82% | 67% | 0.698 | 0.609 | 85 | 104 | 0.52 | 0.03 |
| 110k | 78% | 75% | 78% | 68% | 0.694 | 0.612 | 83 | 114 | 0.51 | 0.03 |
| 115k | 78% | 79% | 79% | 68% | 0.701 | 0.621 | 85 | 111 | 0.51 | 0.03 |
| 120k | 78% | 79% | 79% | 72% | 0.709 | 0.630 | 87 | 113 | 0.51 | 0.03 |
| 125k | 78% | 82% | 79% | 71% | 0.709 | 0.636 | 86 | 110 | 0.51 | 0.04 |
| 130k | 78% | 82% | 81% | 67% | 0.708 | 0.639 | 86 | 104 | 0.51 | 0.03 |
| 135k | 78% | 82% | 79% | 73% | 0.710 | 0.644 | 83 | 96 | 0.51 | 0.03 |
| 140k | 75% | 84% | 82% | 70% | 0.705 | 0.648 | 84 | 115 | 0.50 | 0.03 |
| 145k | 74% | 84% | 86% | 69% | 0.699 | 0.657 | 82 | 112 | 0.50 | 0.03 |
| 150k | 75% | 82% | 81% | 71% | 0.704 | 0.658 | 82 | 109 | 0.50 | 0.03 |
| 155k | 78% | 84% | 81% | 71% | 0.705 | 0.656 | 81 | 110 | 0.50 | 0.03 |
| 160k | 78% | 84% | 74% | 69% | 0.706 | 0.666 | 82 | 111 | 0.49 | 0.03 |
| 165k | 75% | 83% | 78% | 67% | 0.701 | 0.670 | 82 | 106 | 0.49 | 0.03 |
| 170k | 76% | 84% | 84% | 66% | 0.701 | 0.677 | 80 | 102 | 0.48 | 0.03 |
| 175k | 77% | 84% | 84% | 63% | 0.704 | 0.679 | 79 | 102 | 0.48 | 0.03 |
| 180k | 77% | 82% | 85% | 62% | 0.703 | 0.682 | 77 | 91 | 0.47 | 0.03 |
| 185k | 78% | 82% | 84% | 64% | 0.706 | 0.682 | 76 | 101 | 0.48 | 0.03 |
| 190k | 79% | 81% | 83% | 65% | 0.708 | 0.679 | 76 | 102 | 0.47 | 0.03 |
| 195k | 78% | 83% | 83% | 66% | 0.715 | 0.679 | 74 | 98 | 0.46 | 0.03 |
| 200k | 78% | 82% | 80% | 68% | 0.715 | 0.672 | 75 | 94 | 0.46 | 0.03 |

## Benchmark per checkpoint (val, EMA; E006 = s=1 columns renamed)

| step | FID E006 | E007 | R@3 E006 | E007 | TMR sim E006 | E007 | MM-Dist E006 | E007 | Foot slide cm/s E006 | E007 | Jerk m/s³ E006 | E007 | held-out loss E006 | E007 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50k | 0.341 | 1.914 | 0.836 | 0.735 | 0.542 | 0.395 | 2.777 | 3.496 | 9.360 | 15.002 | 44.383 | 70.224 | 0.2057 | 0.1043 |
| 100k | 0.292 | 0.765 | 0.846 | 0.760 | 0.569 | 0.465 | 2.735 | 3.311 | 8.386 | 16.208 | 46.217 | 57.509 | 0.1911 | 0.0987 |
| 150k | 0.250 | 0.703 | 0.831 | 0.766 | 0.571 | 0.480 | 2.765 | 3.246 | 8.281 | 15.831 | 47.049 | 54.741 | 0.1890 | 0.1003 |
| 170k | 0.244 | 0.683 | 0.822 | 0.762 | 0.570 | 0.484 | 2.780 | 3.258 | 8.093 | 15.977 | 46.734 | 52.673 | 0.1895 | 0.1016 |
| 180k | 0.258 | 0.672 | 0.828 | 0.774 | 0.574 | 0.487 | 2.757 | 3.235 | 8.070 | 15.833 | 46.388 | 50.198 | 0.1897 | 0.1027 |
| 190k | 0.261 | 0.673 | 0.828 | 0.776 | 0.575 | 0.489 | 2.769 | 3.219 | 8.144 | 15.690 | 47.279 | 50.224 | 0.1897 | 0.1037 |
| 200k | 0.249 | 0.631 | 0.827 | 0.771 | 0.576 | 0.489 | 2.769 | 3.213 | 8.165 | 15.683 | 47.575 | 49.545 | 0.1904 | 0.1054 |

**Caveats:** one seed per run; TMR shares training data with the evaluator; only 2 of the 12 order checks are validated on real motions; E007 is scored after IK (bone lengths forced correct), see the raw-joint rows; starting weights differ from E006 in the input/output layers (66 vs 263 wide), which also shifts the RNG stream of the other layers; losses are in normalised XYZ units, not comparable.
