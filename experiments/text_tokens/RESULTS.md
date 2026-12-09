# E005b vs E005: Qwen token sequence added to the pooled Qwen vector

Generated 2026-12-09 21:04 by `experiments/text_tokens/compare.py`; design: `docs/superpowers/specs/2026-12-09-e005b-qwen-token-text-design.md`. E005b = E005 + the caption's Qwen tokens (PCA-512) in the encoder input; same recipe, seed and starting weights. One seed per run. E003 (CLIP) shown for reference.

![E005b vs E005 vs E003](plots/compare.png)

## Window 170k–200k, E005b vs E005 (val split, EMA weights, CFG 2.5; 4 checkpoints × 3 reps)

| Metric | E005 (Qwen vector) | E005b (Qwen vector + tokens) | Δ E005b−E005 [95% CI] | |
|---|---|---|---|---|
| FID | 0.501 | 0.374 | -0.127 [-0.154, -0.100] | better |
| R@1 | 0.528 | 0.535 | +0.007 [-0.003, +0.017] | ≈ |
| R@3 | 0.818 | 0.836 | +0.018 [+0.011, +0.024] | better |
| MM-Dist | 2.895 | 2.781 | -0.114 [-0.137, -0.090] | better |
| Diversity | 10.511 | 10.415 | -0.096 [-0.204, +0.006] | ≈ |
| TMR sim | 0.522 | 0.547 | +0.025 [+0.021, +0.029] | better |
| Foot slide cm/s | 7.208 | 7.283 | +0.075 [-0.016, +0.166] | ≈ |

**Raw weights** (secondary):

| Metric | E005 (Qwen vector) | E005b (Qwen vector + tokens) | Δ E005b−E005 [95% CI] | |
|---|---|---|---|---|
| FID | 0.511 | 0.525 | +0.014 [-0.117, +0.146] | ≈ |
| R@1 | 0.477 | 0.487 | +0.010 [-0.002, +0.021] | ≈ |
| R@3 | 0.778 | 0.792 | +0.014 [+0.004, +0.024] | better |
| MM-Dist | 3.132 | 3.020 | -0.112 [-0.171, -0.059] | better |
| Diversity | 10.129 | 9.999 | -0.130 [-0.245, -0.016] | lower |
| TMR sim | 0.457 | 0.484 | +0.027 [+0.017, +0.038] | better |
| Foot slide cm/s | 7.994 | 7.887 | -0.107 [-0.452, +0.233] | ≈ |

**APG (scale 4, η 0) at 200k** (secondary; one checkpoint):

| Metric | E005 (Qwen vector) | E005b (Qwen vector + tokens) | Δ E005b−E005 [95% CI] | |
|---|---|---|---|---|
| FID | 0.388 | 0.267 | -0.122 [-0.151, -0.090] | better |
| R@1 | 0.559 | 0.552 | -0.007 [-0.025, +0.009] | ≈ |
| R@3 | 0.841 | 0.851 | +0.009 [-0.006, +0.023] | ≈ |
| MM-Dist | 2.751 | 2.716 | -0.035 [-0.069, -0.012] | better |
| Diversity | 10.476 | 10.190 | -0.285 [-0.479, -0.125] | lower |
| TMR sim | 0.544 | 0.565 | +0.021 [+0.016, +0.027] | better |
| Foot slide cm/s | 7.738 | 8.531 | +0.793 [+0.640, +0.945] | worse |

## Test split at 200k (EMA, CFG 2.5, 20 reps)

| Metric | E005 | E005b | Δ [95% CI] |
|---|---|---|---|
| FID | 0.524 | 0.420 | -0.104 [-0.140, -0.068] |
| R@1 | 0.525 | 0.545 | +0.020 [+0.011, +0.030] |
| R@3 | 0.822 | 0.835 | +0.013 [+0.006, +0.020] |
| MM-Dist | 2.912 | 2.801 | -0.110 [-0.143, -0.079] |
| Diversity | 10.162 | 10.072 | -0.090 [-0.208, +0.035] |
| TMR sim | 0.518 | 0.543 | +0.025 [+0.021, +0.029] |
| Foot slide cm/s | 7.353 | 7.503 | +0.150 [+0.060, +0.237] |

## Predictions (written before the run) and what happened

- Order checks pooled up clearly (≥ 70%): E003 33%, E005 38% → E005b 59%, Δ +20% [+12%, +29%]
- Sit-then-stand up: 15% → 10%, Δ -5% [-25%, +15%]
- 3 jumps then turn: 30% → 20%, Δ -10% [-35%, +15%]
- Right-leg kick up (≥ 80%): 65% → 85%, Δ +20% [-5%, +45%]
- 3 squats unchanged: 0% → 0%, Δ +0% [+0%, +0%]
- Jumping jack (E005 regression vs E003): 20% → 20%, Δ +0% [-25%, +25%]
- R@3 ≈ or slightly better: +0.018 [+0.011, +0.024] → better
- FID ≈: -0.127 [-0.154, -0.100] → better
- TMR sim ≈ or slightly better: +0.025 [+0.021, +0.029] → better
- Diversity: -0.096 [-0.204, +0.006] → ≈
- Foot sliding: +0.075 [-0.016, +0.166] → ≈

**Decision rule** (keep the token path if the pooled order checks improve beyond their CI and neither FID nor R@3 is worse beyond its CI): **met** (order up; FID better; R@3 better).

## Order checks at 175k, 200k (seeds 0–9, same noise in all runs)

| Prompt | Check | E003 | E005 | E005b | Δ E005b−E005 [95% CI] |
|---|---|---|---|---|---|
| a person walks forward, then sits down. | walking centre before sitting centre | 100% | 100% | 100% | +0% [+0%, +0%] |
| a person sits down, then stands up and walks forward. | sitting centre before walking centre | 0% | 60% | 100% | +40% [+20%, +60%] |
| a person jumps up and down in place, then walks forward. | jumps before walking centre | 15% | 5% | 50% | +45% [+20%, +70%] |
| a person walks forward, then jumps up and down in place. | walking centre before jumps | 15% | 10% | 0% | -10% [-25%, +0%] |
| a person walks forward, then starts running. | speeds up: 2nd half of the movement ≥ 1.3× faster, faster half > 1.6 m/s | 0% | 0% | 5% | +5% [+0%, +15%] |
| a person runs forward, then slows down to a walk. | slows down: 1st half of the movement ≥ 1.3× faster, faster half > 1.6 m/s | 65% | 100% | 100% | +0% [+0%, +0%] |
| a person raises their left arm above their head, then raises their right arm above their head. | left arm up first, right arm up later | 5% | 25% | 10% | -15% [-40%, +5%] |
| a person raises their right arm above their head, then raises their left arm above their head. | right arm up first, left arm up later | 30% | 10% | 25% | +15% [-5%, +40%] |
| a person waves with their right hand, then walks forward. | right hand at/above shoulder (wave) before walking centre | 0% | 5% | 80% | +75% [+55%, +95%] |
| a person walks forward, then waves with their right hand. | walking centre before right hand at/above shoulder (wave) | 95% | 80% | 95% | +15% [-5%, +35%] |
| a person turns left, then turns right. | turns left (≥ 45°) first, then right | 40% | 25% | 50% | +25% [-5%, +55%] |
| a person turns right, then turns left. | turns right (≥ 45°) first, then left | 30% | 40% | 90% | +50% [+25%, +75%] |

## 18-prompt checks at 175k, 200k, E005b vs E005 (seeds 0–9, paired)

| Prompt | Check | E005 | E005b | Δ [95% CI] | TMR E005 | TMR E005b | Δ TMR |
|---|---|---|---|---|---|---|---|
| a person does a jumping jack in place. | jumps, both hands above the head | 20% | 20% | +0% [-25%, +25%] | 0.76 | 0.75 | -0.01 |
| a person walks in a counterclockwise circle. | turns ≥ 180° counterclockwise | 85% | 100% | +15% [+0%, +30%] | 0.79 | 0.83 | +0.04 |
| a person slowly waves with their left hand twice | left wrist above shoulder, right hand stays down | 90% | 100% | +10% [+0%, +25%] | 0.78 | 0.72 | -0.06 |
| a man squats deeply three times while raising bot… | exactly 3 deep squats | 0% | 0% | +0% [+0%, +0%] | 0.81 | 0.78 | -0.03 |
| a man takes one step back, sits down, then stands… | sits (pelvis < 65% of standing), ends standing | 15% | 10% | -5% [-25%, +15%] | 0.79 | 0.81 | +0.02 |
| a person runs forward and jumps over something, t… | (no check) | — | — | — | 0.66 | 0.80 | +0.14 |
| someone crawls across the floor then stands up. | on the floor (pelvis < 0.6 m), ends standing (> 0.85 m) | 70% | 100% | +30% [+10%, +50%] | 0.58 | 0.59 | +0.02 |
| a person walks up stairs turns left and walks bac… | goes up ≥ 0.5 m and back down | 100% | 100% | +0% [+0%, +0%] | 0.82 | 0.83 | +0.02 |
| a person walks like a zombie confused throughout … | arms raised to shoulder height > 50% of the time | 100% | 100% | +0% [+0%, +0%] | 0.66 | 0.66 | -0.00 |
| a person is playing the violin. | (no check) | — | — | — | 0.80 | 0.84 | +0.04 |
| a person swims freestyle. | body horizontal (> 60°) > 50% of the time | 100% | 100% | +0% [+0%, +0%] | 0.90 | 0.88 | -0.02 |
| a person kicks with their right leg and then punc… | kicks with the right leg (right ankle rises > 0.4 m, more than the left) | 65% | 85% | +20% [-5%, +45%] | 0.65 | 0.65 | +0.01 |
| a person jumps three times, then turns left and w… | exactly 3 jumps | 30% | 20% | -10% [-35%, +15%] | 0.58 | 0.56 | -0.03 |
| a person does a cartwheel. | goes upside down (≥ 5 frames) | 100% | 100% | +0% [+0%, +0%] | 0.64 | 0.63 | -0.01 |
| a person does a backflip. | goes upside down (≥ 5 frames) | 95% | 90% | -5% [-20%, +10%] | 0.62 | 0.60 | -0.02 |
| a person walks slowly and sadly with their head d… | (no check) | — | — | — | 0.51 | 0.50 | -0.01 |
| a person walks forward while juggling. | (no check) | — | — | — | 0.32 | 0.55 | +0.23 |
| a person jogs in a figure eight. | (no check) | — | — | — | 0.66 | 0.65 | -0.01 |

## Every evaluated step (val, EMA, CFG 2.5)

| step | FID E003 | FID E005 | FID E005b | R@3 E003 | R@3 E005 | R@3 E005b | TMR E003 | TMR E005 | TMR E005b | slide E003 | slide E005 | slide E005b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5k | 41.255 | 42.346 | 31.118 | 0.111 | 0.101 | 0.138 | -0.005 | -0.006 | 0.008 | 17.22 | 20.55 | 16.68 |
| 10k | 39.452 | 47.038 | 29.655 | 0.212 | 0.145 | 0.322 | 0.024 | 0.009 | 0.070 | 19.69 | 18.05 | 20.88 |
| 15k | 26.141 | 38.276 | 23.290 | 0.315 | 0.230 | 0.387 | 0.085 | 0.045 | 0.137 | 11.66 | 11.98 | 14.61 |
| 20k | 12.543 | 19.264 | 9.432 | 0.391 | 0.359 | 0.480 | 0.133 | 0.124 | 0.222 | 9.61 | 8.69 | 9.91 |
| 25k | 7.150 | 7.048 | 5.056 | 0.488 | 0.513 | 0.590 | 0.188 | 0.226 | 0.297 | 8.87 | 8.27 | 8.39 |
| 30k | 4.675 | 4.954 | 3.146 | 0.540 | 0.591 | 0.654 | 0.227 | 0.279 | 0.343 | 7.90 | 7.90 | 7.82 |
| 35k | 2.870 | 3.113 | 1.818 | 0.593 | 0.640 | 0.710 | 0.263 | 0.321 | 0.382 | 7.36 | 7.26 | 8.17 |
| 40k | 2.022 | 1.966 | 1.347 | 0.648 | 0.680 | 0.736 | 0.293 | 0.356 | 0.406 | 7.39 | 7.21 | 8.17 |
| 45k | 1.606 | 1.441 | 1.154 | 0.669 | 0.709 | 0.754 | 0.312 | 0.383 | 0.423 | 7.50 | 7.25 | 8.06 |
| 50k | 1.355 | 1.199 | 0.951 | 0.685 | 0.732 | 0.766 | 0.331 | 0.399 | 0.439 | 7.43 | 7.25 | 8.15 |
| 60k | 1.077 | 0.864 | 0.699 | 0.711 | 0.744 | 0.785 | 0.353 | 0.422 | 0.461 | 7.55 | 7.53 | 7.94 |
| 70k | 0.982 | 0.782 | 0.563 | 0.722 | 0.765 | 0.801 | 0.367 | 0.439 | 0.481 | 7.49 | 7.43 | 8.06 |
| 80k | 0.983 | 0.703 | 0.512 | 0.729 | 0.778 | 0.807 | 0.380 | 0.458 | 0.494 | 7.30 | 7.23 | 8.09 |
| 90k | 0.890 | 0.657 | 0.435 | 0.734 | 0.781 | 0.816 | 0.392 | 0.471 | 0.506 | 7.22 | 7.20 | 7.99 |
| 100k | 0.770 | 0.623 | 0.387 | 0.745 | 0.793 | 0.818 | 0.404 | 0.484 | 0.517 | 7.42 | 7.37 | 8.03 |
| 110k | 0.748 | 0.569 | 0.428 | 0.753 | 0.800 | 0.819 | 0.414 | 0.491 | 0.519 | 7.18 | 7.18 | 7.77 |
| 120k | 0.686 | 0.546 | 0.423 | 0.753 | 0.803 | 0.822 | 0.424 | 0.499 | 0.522 | 7.39 | 7.07 | 7.62 |
| 130k | 0.717 | 0.536 | 0.397 | 0.755 | 0.802 | 0.821 | 0.427 | 0.504 | 0.530 | 7.28 | 7.03 | 7.54 |
| 140k | 0.707 | 0.514 | 0.437 | 0.762 | 0.813 | 0.823 | 0.431 | 0.506 | 0.535 | 7.21 | 6.82 | 7.19 |
| 150k | 0.735 | 0.562 | 0.427 | 0.752 | 0.814 | 0.828 | 0.435 | 0.513 | 0.540 | 7.01 | 6.94 | 7.25 |
| 160k | 0.707 | 0.555 | 0.384 | 0.756 | 0.812 | 0.826 | 0.438 | 0.516 | 0.541 | 7.17 | 7.10 | 7.33 |
| 170k | 0.682 | 0.526 | 0.385 | 0.758 | 0.811 | 0.829 | 0.444 | 0.518 | 0.542 | 7.09 | 7.04 | 7.30 |
| 180k | 0.750 | 0.521 | 0.380 | 0.766 | 0.815 | 0.835 | 0.444 | 0.519 | 0.545 | 6.91 | 7.17 | 7.22 |
| 190k | 0.676 | 0.489 | 0.369 | 0.772 | 0.819 | 0.838 | 0.445 | 0.524 | 0.549 | 7.06 | 7.30 | 7.27 |
| 200k | 0.655 | 0.469 | 0.363 | 0.776 | 0.827 | 0.842 | 0.451 | 0.527 | 0.552 | 7.02 | 7.32 | 7.33 |

**Caveats:** one seed per run; TMR shares training data with the benchmark evaluator; E005b sees longer sequences, so its noise and dropout streams are not paired with E005 after step 0 (data order and starting weights are).
