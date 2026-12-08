# E005 vs E003: Qwen3-Embedding-4B (PCA-512) vs CLIP text vectors

Generated 2026-12-04 08:25 by `experiments/text_encoder/compare.py`; design: `docs/superpowers/specs/2026-12-03-e005-qwen-text-encoder-design.md`. Same recipe, seed and start; only the 512 numbers per caption differ. One seed per run.

![E005 vs E003](plots/compare.png)

## Window 170k–200k (val split, EMA weights, CFG 2.5; 4 checkpoints × 3 reps)

| Metric | E003 (CLIP) | E005 (Qwen) | Δ E005−E003 [95% CI] | |
|---|---|---|---|---|
| FID | 0.691 | 0.501 | -0.189 [-0.220, -0.160] | better |
| R@1 | 0.475 | 0.528 | +0.053 [+0.040, +0.066] | better |
| R@3 | 0.768 | 0.818 | +0.050 [+0.043, +0.059] | better |
| MM-Dist | 3.149 | 2.895 | -0.254 [-0.299, -0.207] | better |
| Diversity | 10.560 | 10.511 | -0.049 [-0.222, +0.128] | ≈ |
| TMR sim | 0.446 | 0.522 | +0.076 [+0.072, +0.080] | better |
| Foot slide cm/s | 7.019 | 7.208 | +0.189 [+0.082, +0.293] | worse |

**Raw weights** (secondary):

| Metric | E003 (CLIP) | E005 (Qwen) | Δ E005−E003 [95% CI] | |
|---|---|---|---|---|
| FID | 0.973 | 0.511 | -0.461 [-0.615, -0.304] | better |
| R@1 | 0.411 | 0.477 | +0.066 [+0.051, +0.081] | better |
| R@3 | 0.710 | 0.778 | +0.069 [+0.057, +0.080] | better |
| MM-Dist | 3.545 | 3.132 | -0.412 [-0.494, -0.331] | better |
| Diversity | 10.147 | 10.129 | -0.018 [-0.149, +0.116] | ≈ |
| TMR sim | 0.380 | 0.457 | +0.077 [+0.066, +0.089] | better |
| Foot slide cm/s | 7.667 | 7.994 | +0.327 [-0.068, +0.722] | ≈ |

**APG (scale 4, η 0) at 200k** (secondary; one checkpoint):

| Metric | E003 (CLIP) | E005 (Qwen) | Δ E005−E003 [95% CI] | |
|---|---|---|---|---|
| FID | 0.535 | 0.388 | -0.147 [-0.219, -0.090] | better |
| R@1 | 0.502 | 0.559 | +0.057 [+0.035, +0.078] | better |
| R@3 | 0.787 | 0.841 | +0.054 [+0.043, +0.066] | better |
| MM-Dist | 3.027 | 2.751 | -0.276 [-0.327, -0.227] | better |
| Diversity | 10.596 | 10.476 | -0.120 [-0.384, +0.140] | ≈ |
| TMR sim | 0.462 | 0.544 | +0.081 [+0.076, +0.085] | better |
| Foot slide cm/s | 7.436 | 7.738 | +0.302 [+0.162, +0.441] | worse |

## Test split at 200k (EMA, CFG 2.5, 20 reps)

| Metric | E003 | E005 | Δ [95% CI] |
|---|---|---|---|
| FID | 0.752 | 0.524 | -0.227 [-0.276, -0.180] |
| R@1 | 0.471 | 0.525 | +0.054 [+0.043, +0.063] |
| R@3 | 0.772 | 0.822 | +0.050 [+0.042, +0.058] |
| MM-Dist | 3.215 | 2.912 | -0.303 [-0.338, -0.267] |
| Diversity | 10.234 | 10.162 | -0.071 [-0.198, +0.058] |
| TMR sim | 0.439 | 0.518 | +0.079 [+0.075, +0.084] |
| Foot slide cm/s | 7.091 | 7.353 | +0.263 [+0.173, +0.355] |

## Predictions (written before the run) and what happened

- R@3 up: +0.050 [+0.043, +0.059] → better
- FID about equal: -0.189 [-0.220, -0.160] → better
- Diversity unchanged: -0.049 [-0.222, +0.128] → ≈
- Foot sliding unchanged: +0.189 [+0.082, +0.293] → worse
- Right-leg kick check up clearly: 35% → 65%, Δ +30% [+0%, +60%]
- Counting up: 3 squats 0% → 0%, Δ +0% [+0%, +0%]; 3 jumps 25% → 30%, Δ +5% [-25%, +35%]
- Sit-then-stand unchanged: 10% → 15%, Δ +5% [-15%, +25%]

**Decision rule** (keep Qwen if R@3 or the counting/left-right checks improve beyond their CI and FID is not worse beyond its CI): benchmark part → met (R@3 up, FID not worse).

## Prompt checks at 175k, 200k (seeds 0–9, paired: same noise in both runs)

| Prompt | Check | E003 | E005 | Δ [95% CI] | TMR E003 | TMR E005 | Δ TMR |
|---|---|---|---|---|---|---|---|
| a person does a jumping jack in place. | jumps, both hands above the head | 75% | 20% | -55% [-80%, -30%] | 0.74 | 0.76 | +0.02 |
| a person walks in a counterclockwise circle. | turns ≥ 180° counterclockwise | 30% | 85% | +55% [+30%, +80%] | 0.71 | 0.79 | +0.08 |
| a person slowly waves with their left hand twice | left wrist above shoulder, right hand stays down | 100% | 90% | -10% [-25%, +0%] | 0.80 | 0.78 | -0.02 |
| a man squats deeply three times while raising bot… | exactly 3 deep squats | 0% | 0% | +0% [+0%, +0%] | 0.80 | 0.81 | +0.02 |
| a man takes one step back, sits down, then stands… | sits (pelvis < 65% of standing), ends standing | 10% | 15% | +5% [-15%, +25%] | 0.70 | 0.79 | +0.09 |
| a person runs forward and jumps over something, t… | (no check) | — | — | — | 0.71 | 0.66 | -0.05 |
| someone crawls across the floor then stands up. | on the floor (pelvis < 0.6 m), ends standing (> 0.85 m) | 10% | 70% | +60% [+35%, +85%] | 0.48 | 0.58 | +0.09 |
| a person walks up stairs turns left and walks bac… | goes up ≥ 0.5 m and back down | 40% | 100% | +60% [+40%, +80%] | 0.77 | 0.82 | +0.05 |
| a person walks like a zombie confused throughout … | arms raised to shoulder height > 50% of the time | 100% | 100% | +0% [+0%, +0%] | 0.64 | 0.66 | +0.02 |
| a person is playing the violin. | (no check) | — | — | — | 0.71 | 0.80 | +0.09 |
| a person swims freestyle. | body horizontal (> 60°) > 50% of the time | 100% | 100% | +0% [+0%, +0%] | 0.88 | 0.90 | +0.03 |
| a person kicks with their right leg and then punc… | kicks with the right leg (right ankle rises > 0.4 m, more than the left) | 35% | 65% | +30% [+0%, +60%] | 0.62 | 0.65 | +0.02 |
| a person jumps three times, then turns left and w… | exactly 3 jumps | 25% | 30% | +5% [-25%, +35%] | 0.58 | 0.58 | +0.01 |
| a person does a cartwheel. | goes upside down (≥ 5 frames) | 100% | 100% | +0% [+0%, +0%] | 0.60 | 0.64 | +0.04 |
| a person does a backflip. | goes upside down (≥ 5 frames) | 85% | 95% | +10% [-10%, +30%] | 0.55 | 0.62 | +0.07 |
| a person walks slowly and sadly with their head d… | (no check) | — | — | — | 0.50 | 0.51 | +0.01 |
| a person walks forward while juggling. | (no check) | — | — | — | 0.36 | 0.32 | -0.04 |
| a person jogs in a figure eight. | (no check) | — | — | — | 0.62 | 0.66 | +0.04 |

## Every evaluated step (val, EMA, CFG 2.5)

| step | FID E003 | FID E005 | R@3 E003 | R@3 E005 | MM E003 | MM E005 | TMR E003 | TMR E005 | val loss E003 | val loss E005 |
|---|---|---|---|---|---|---|---|---|---|---|
| 5k | 41.255 | 42.346 | 0.111 | 0.101 | 7.777 | 7.829 | -0.005 | -0.006 | 0.7492 | 0.7435 |
| 10k | 39.452 | 47.038 | 0.212 | 0.145 | 7.265 | 7.768 | 0.024 | 0.009 | 0.3370 | 0.3306 |
| 15k | 26.141 | 38.276 | 0.315 | 0.230 | 6.600 | 7.372 | 0.085 | 0.045 | 0.1873 | 0.1874 |
| 20k | 12.543 | 19.264 | 0.391 | 0.359 | 5.843 | 6.326 | 0.133 | 0.124 | 0.1261 | 0.1275 |
| 25k | 7.150 | 7.048 | 0.488 | 0.513 | 5.112 | 5.012 | 0.188 | 0.226 | 0.0986 | 0.0997 |
| 30k | 4.675 | 4.954 | 0.540 | 0.591 | 4.756 | 4.537 | 0.227 | 0.279 | 0.0849 | 0.0854 |
| 35k | 2.870 | 3.113 | 0.593 | 0.640 | 4.358 | 4.153 | 0.263 | 0.321 | 0.0774 | 0.0775 |
| 40k | 2.022 | 1.966 | 0.648 | 0.680 | 4.039 | 3.818 | 0.293 | 0.356 | 0.0728 | 0.0728 |
| 45k | 1.606 | 1.441 | 0.669 | 0.709 | 3.861 | 3.585 | 0.312 | 0.383 | 0.0697 | 0.0696 |
| 50k | 1.355 | 1.199 | 0.685 | 0.732 | 3.746 | 3.457 | 0.331 | 0.399 | 0.0676 | 0.0673 |
| 60k | 1.077 | 0.864 | 0.711 | 0.744 | 3.587 | 3.309 | 0.353 | 0.422 | 0.0646 | 0.0641 |
| 70k | 0.982 | 0.782 | 0.722 | 0.765 | 3.507 | 3.208 | 0.367 | 0.439 | 0.0626 | 0.0622 |
| 80k | 0.983 | 0.703 | 0.729 | 0.778 | 3.472 | 3.126 | 0.380 | 0.458 | 0.0609 | 0.0605 |
| 90k | 0.890 | 0.657 | 0.734 | 0.781 | 3.412 | 3.078 | 0.392 | 0.471 | 0.0597 | 0.0592 |
| 100k | 0.770 | 0.623 | 0.745 | 0.793 | 3.340 | 3.032 | 0.404 | 0.484 | 0.0588 | 0.0582 |
| 110k | 0.748 | 0.569 | 0.753 | 0.800 | 3.294 | 2.997 | 0.414 | 0.491 | 0.0579 | 0.0574 |
| 120k | 0.686 | 0.546 | 0.753 | 0.803 | 3.257 | 2.971 | 0.424 | 0.499 | 0.0572 | 0.0567 |
| 130k | 0.717 | 0.536 | 0.755 | 0.802 | 3.274 | 2.951 | 0.427 | 0.504 | 0.0566 | 0.0560 |
| 140k | 0.707 | 0.514 | 0.762 | 0.813 | 3.232 | 2.923 | 0.431 | 0.506 | 0.0561 | 0.0558 |
| 150k | 0.735 | 0.562 | 0.752 | 0.814 | 3.238 | 2.905 | 0.435 | 0.513 | 0.0556 | 0.0551 |
| 160k | 0.707 | 0.555 | 0.756 | 0.812 | 3.210 | 2.922 | 0.438 | 0.516 | 0.0552 | 0.0547 |
| 170k | 0.682 | 0.526 | 0.758 | 0.811 | 3.192 | 2.919 | 0.444 | 0.518 | 0.0548 | 0.0543 |
| 180k | 0.750 | 0.521 | 0.766 | 0.815 | 3.170 | 2.915 | 0.444 | 0.519 | 0.0545 | 0.0540 |
| 190k | 0.676 | 0.489 | 0.772 | 0.819 | 3.130 | 2.886 | 0.445 | 0.524 | 0.0543 | 0.0537 |
| 200k | 0.655 | 0.469 | 0.776 | 0.827 | 3.105 | 2.862 | 0.451 | 0.527 | 0.0541 | 0.0535 |

**Caveats:** one seed per run; TMR shares training data with the benchmark evaluator; the probe used hand-written triples; Qwen reads full captions while MDM's CLIP truncates 16% of them at 20 tokens.
