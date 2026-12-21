# E005d vs E005b: word tokens through cross-attention vs in the encoder sequence — final

Generated 2026-12-13 15:25 by `experiments/text_xattn/compare.py`; design: `docs/superpowers/specs/2026-12-13-e005d-text-cross-attention-design.md`. Same seed, data order and starting weights for every E005b layer (E005d adds 8 cross-attention blocks). One seed per run. Checks: 18 + 12 order prompts × seeds 0–9 every 5k, same noise in both runs.

![E005d vs E005b](plots/compare.png)

## Prompt and order checks, 170k–200k (7 checkpoints, paired per sample)

| | E005b (tokens in sequence) | E005d (tokens via cross-attention) | Δ [95% CI] | |
|---|---|---|---|---|
| 18-prompt checks, pooled | 71% | 70% | -1.0% [-2.9%, +0.9%] | ≈ |
| order checks, pooled | 61% | 75% | +14.2% [+11.1%, +17.5%] | better |
| TMR sim, 18 prompts | 0.706 | 0.717 | +0.011 [+0.006, +0.016] | better |
| TMR sim, order prompts | 0.538 | 0.602 | +0.064 [+0.056, +0.074] | better |

## Benchmark (val, EMA weights, CFG 2.5)

**Window 170k–200k** (4 checkpoints × 3 reps):

| Metric | E005b (tokens in sequence) | E005d (tokens via cross-attention) | Δ E005d−E005b [95% CI] | |
|---|---|---|---|---|
| FID | 0.374 | 0.309 | -0.065 [-0.092, -0.041] | better |
| R@1 | 0.535 | 0.550 | +0.015 [+0.007, +0.023] | better |
| R@3 | 0.836 | 0.845 | +0.009 [+0.001, +0.016] | better |
| MM-Dist | 2.781 | 2.732 | -0.049 [-0.068, -0.029] | better |
| Diversity | 10.415 | 10.359 | -0.056 [-0.134, +0.025] | ≈ |
| TMR sim | 0.547 | 0.558 | +0.011 [+0.008, +0.015] | better |
| Foot slide cm/s | 7.283 | 7.146 | -0.137 [-0.211, -0.066] | better |

| step | FID E005b | E005d | R@3 E005b | E005d | TMR sim E005b | E005d | MM-Dist E005b | E005d | Foot slide cm/s E005b | E005d | held-out loss E005b | E005d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50k | 0.951 | 0.626 | 0.766 | 0.803 | 0.439 | 0.483 | 3.221 | 2.991 | 8.146 | 7.551 | 0.0670 | 0.0660 |
| 100k | 0.387 | 0.399 | 0.818 | 0.836 | 0.517 | 0.547 | 2.877 | 2.744 | 8.030 | 7.210 | 0.0583 | 0.0573 |
| 150k | 0.427 | 0.342 | 0.828 | 0.840 | 0.540 | 0.555 | 2.803 | 2.729 | 7.249 | 7.142 | 0.0552 | 0.0546 |
| 170k | 0.385 | 0.313 | 0.829 | 0.842 | 0.542 | 0.558 | 2.790 | 2.732 | 7.303 | 7.240 | 0.0545 | 0.0540 |
| 180k | 0.380 | 0.309 | 0.835 | 0.840 | 0.545 | 0.559 | 2.788 | 2.739 | 7.224 | 7.129 | 0.0542 | 0.0537 |
| 190k | 0.369 | 0.305 | 0.838 | 0.850 | 0.549 | 0.559 | 2.787 | 2.721 | 7.271 | 7.132 | 0.0539 | 0.0534 |
| 200k | 0.363 | 0.308 | 0.842 | 0.847 | 0.552 | 0.558 | 2.760 | 2.735 | 7.335 | 7.082 | 0.0536 | 0.0533 |

## Test split at 200k (EMA, 20 reps)

| Metric | E005b | E005d | Δ [95% CI] |
|---|---|---|---|
| FID | 0.420 | 0.388 | -0.032 [-0.069, +0.005] |
| R@1 | 0.545 | 0.555 | +0.010 [+0.000, +0.019] |
| R@3 | 0.835 | 0.835 | +0.000 [-0.006, +0.007] |
| MM-Dist | 2.801 | 2.786 | -0.016 [-0.047, +0.015] |
| Diversity | 10.072 | 9.988 | -0.084 [-0.201, +0.029] |
| TMR sim | 0.543 | 0.549 | +0.007 [+0.003, +0.010] |
| Foot slide cm/s | 7.503 | 7.237 | -0.266 [-0.361, -0.174] |

## Predictions (written before the run) and what happened

- FID about equal (|Δ| < 0.05): -0.065 [-0.092, -0.041] → better
- R@3 about equal (|Δ| < 0.01): +0.009 [+0.001, +0.016] → better
- TMR about equal (|Δ| < 0.01): +0.011 [+0.008, +0.015] → better
- Foot sliding unchanged: -0.137 [-0.211, -0.066] → better
- Checks about equal (±5 points), 170k–200k: prompts -1.0% [-2.9%, +0.9%], order +14.2% [+11.1%, +17.5%]

**Decision rule** (adopt cross-attention only if clearly better on FID, R@3 or TMR beyond the CI and nothing worse beyond its CI, incl. the pooled checks): **adopt cross-attention (E005d)** (clearly better: yes; anything worse: no).

## Checks at every 5k step

| step | prompt checks E005b | E005d | order checks E005b | E005d | TMR (prompts) E005b | E005d |
|---|---|---|---|---|---|---|
| 5k | 0% | 2% | 0% | 0% | 0.006 | 0.084 |
| 10k | 5% | 13% | 0% | 0% | 0.030 | 0.262 |
| 15k | 4% | 22% | 1% | 0% | 0.125 | 0.279 |
| 20k | 11% | 28% | 2% | 3% | 0.256 | 0.341 |
| 25k | 18% | 38% | 5% | 10% | 0.332 | 0.441 |
| 30k | 30% | 38% | 14% | 17% | 0.429 | 0.518 |
| 35k | 39% | 41% | 16% | 23% | 0.515 | 0.566 |
| 40k | 47% | 44% | 19% | 32% | 0.549 | 0.605 |
| 45k | 54% | 50% | 23% | 31% | 0.574 | 0.632 |
| 50k | 55% | 52% | 30% | 38% | 0.603 | 0.638 |
| 55k | 60% | 51% | 32% | 44% | 0.617 | 0.645 |
| 60k | 60% | 54% | 39% | 50% | 0.629 | 0.665 |
| 65k | 62% | 58% | 37% | 49% | 0.636 | 0.683 |
| 70k | 64% | 59% | 43% | 50% | 0.649 | 0.683 |
| 75k | 68% | 63% | 46% | 52% | 0.654 | 0.693 |
| 80k | 67% | 61% | 47% | 57% | 0.652 | 0.693 |
| 85k | 71% | 65% | 45% | 57% | 0.654 | 0.697 |
| 90k | 69% | 65% | 46% | 62% | 0.662 | 0.700 |
| 95k | 72% | 68% | 48% | 63% | 0.663 | 0.702 |
| 100k | 71% | 65% | 49% | 67% | 0.663 | 0.706 |
| 105k | 72% | 65% | 52% | 65% | 0.662 | 0.697 |
| 110k | 73% | 66% | 56% | 63% | 0.672 | 0.694 |
| 115k | 72% | 69% | 53% | 66% | 0.677 | 0.693 |
| 120k | 72% | 70% | 56% | 71% | 0.671 | 0.696 |
| 125k | 75% | 69% | 56% | 72% | 0.675 | 0.705 |
| 130k | 76% | 68% | 55% | 71% | 0.676 | 0.711 |
| 135k | 78% | 70% | 55% | 70% | 0.678 | 0.714 |
| 140k | 75% | 68% | 56% | 69% | 0.679 | 0.713 |
| 145k | 75% | 66% | 53% | 72% | 0.681 | 0.717 |
| 150k | 75% | 67% | 60% | 74% | 0.687 | 0.714 |
| 155k | 75% | 70% | 60% | 71% | 0.694 | 0.716 |
| 160k | 78% | 69% | 66% | 73% | 0.695 | 0.715 |
| 165k | 77% | 69% | 64% | 73% | 0.697 | 0.720 |
| 170k | 74% | 69% | 61% | 77% | 0.697 | 0.726 |
| 175k | 72% | 68% | 59% | 75% | 0.697 | 0.722 |
| 180k | 72% | 69% | 61% | 79% | 0.703 | 0.718 |
| 185k | 70% | 71% | 62% | 75% | 0.707 | 0.716 |
| 190k | 70% | 72% | 64% | 74% | 0.718 | 0.719 |
| 195k | 69% | 71% | 59% | 72% | 0.716 | 0.717 |
| 200k | 71% | 70% | 58% | 72% | 0.707 | 0.705 |

**Caveats:** one seed per run; TMR shares training data with the evaluator; only 2 of the 12 order checks are validated on real motions; E005d has +8.4M parameters (+46%), reported rather than matched.
