# E005c vs E005b: learned text projection (start = PCA) vs fixed PCA — INTERIM (run still going)

Generated 2026-12-10 12:32 by `experiments/text_proj/compare.py`; design: `docs/superpowers/specs/2026-12-10-e005c-learned-text-projection-design.md`. Same seed, data order and starting function (E005c = E005b at step 0). One seed per run. Checks: 18 + 12 order prompts × seeds 0–9 every 5k, same noise in both runs.

![E005c vs E005b](plots/compare.png)

## Prompt and order checks, 150k–175k (6 checkpoints, paired per sample)

| | E005b (PCA) | E005c (learned, start = PCA) | Δ [95% CI] | |
|---|---|---|---|---|
| 18-prompt checks, pooled | 75% | 74% | -1.3% [-3.3%, +0.8%] | ≈ |
| order checks, pooled | 62% | 58% | -3.5% [-6.4%, -0.6%] | worse |
| TMR sim, 18 prompts | 0.694 | 0.697 | +0.002 [-0.002, +0.007] | ≈ |
| TMR sim, order prompts | 0.538 | 0.535 | -0.004 [-0.014, +0.006] | ≈ |

## Benchmark (val, EMA weights, CFG 2.5)

| step | FID E005b | E005c | R@3 E005b | E005c | TMR sim E005b | E005c | MM-Dist E005b | E005c | Foot slide cm/s E005b | E005c | held-out loss E005b | E005c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50k | 0.951 | 0.880 | 0.766 | 0.775 | 0.439 | 0.446 | 3.221 | 3.163 | 8.146 | 8.207 | 0.0670 | 0.0670 |
| 100k | 0.387 | 0.393 | 0.818 | 0.821 | 0.517 | 0.518 | 2.877 | 2.847 | 8.030 | 7.800 | 0.0583 | 0.0583 |
| 150k | 0.427 | 0.386 | 0.828 | 0.834 | 0.540 | 0.545 | 2.803 | 2.774 | 7.249 | 7.299 | 0.0552 | 0.0552 |
| 170k | 0.385 | 0.374 | 0.829 | 0.836 | 0.542 | 0.548 | 2.790 | 2.763 | 7.303 | 7.197 | 0.0545 | 0.0545 |

## How far the learned projections moved (EMA weights)

| step | proj_text ‖W−W₀‖/‖W₀‖ | outside PCA subspace | proj_tokens ‖W−W₀‖/‖W₀‖ | outside PCA subspace |
|---|---|---|---|---|
| 0k | 0.00% | 0.00% | 0.00% | 0.00% |
| 25k | 6.21% | 2.23% | 5.38% | 2.64% |
| 50k | 8.83% | 3.57% | 8.23% | 4.48% |
| 75k | 10.37% | 4.56% | 10.12% | 5.87% |
| 100k | 11.51% | 5.42% | 11.62% | 7.01% |
| 125k | 12.58% | 6.23% | 12.93% | 8.04% |
| 150k | 13.57% | 6.99% | 14.14% | 8.98% |
| 175k | 14.54% | 7.72% | 15.26% | 9.85% |

## Predictions (written before the run) and what happened

- Benchmark predictions: pending (window 170k–200k).
- Checks about equal (±5 points), 150k–175k: prompts -1.3% [-3.3%, +0.8%], order -3.5% [-6.4%, -0.6%]
- Projections move < 10% by 200k: at 175k proj_text 14.5%, proj_tokens 15.3%

**Decision rule:** pending until the 170k–200k window is complete (interim numbers above).

## Checks at every 5k step

| step | prompt checks E005b | E005c | order checks E005b | E005c | TMR (prompts) E005b | E005c |
|---|---|---|---|---|---|---|
| 5k | 0% | 0% | 0% | 0% | 0.006 | 0.007 |
| 10k | 5% | 4% | 0% | 0% | 0.030 | 0.038 |
| 15k | 4% | 3% | 1% | 2% | 0.125 | 0.112 |
| 20k | 11% | 12% | 2% | 2% | 0.256 | 0.243 |
| 25k | 18% | 25% | 5% | 8% | 0.332 | 0.350 |
| 30k | 30% | 38% | 14% | 15% | 0.429 | 0.456 |
| 35k | 39% | 43% | 16% | 17% | 0.515 | 0.533 |
| 40k | 47% | 48% | 19% | 19% | 0.549 | 0.570 |
| 45k | 54% | 53% | 23% | 20% | 0.574 | 0.593 |
| 50k | 55% | 63% | 30% | 27% | 0.603 | 0.623 |
| 55k | 60% | 62% | 32% | 32% | 0.617 | 0.634 |
| 60k | 60% | 65% | 39% | 37% | 0.629 | 0.649 |
| 65k | 62% | 66% | 37% | 38% | 0.636 | 0.657 |
| 70k | 64% | 69% | 43% | 38% | 0.649 | 0.660 |
| 75k | 68% | 68% | 46% | 44% | 0.654 | 0.660 |
| 80k | 67% | 71% | 47% | 42% | 0.652 | 0.672 |
| 85k | 71% | 70% | 45% | 46% | 0.654 | 0.672 |
| 90k | 69% | 69% | 46% | 48% | 0.662 | 0.678 |
| 95k | 72% | 72% | 48% | 48% | 0.663 | 0.679 |
| 100k | 71% | 70% | 49% | 48% | 0.663 | 0.678 |
| 105k | 72% | 71% | 52% | 54% | 0.662 | 0.675 |
| 110k | 73% | 71% | 56% | 57% | 0.672 | 0.676 |
| 115k | 72% | 72% | 53% | 57% | 0.677 | 0.676 |
| 120k | 72% | 71% | 56% | 57% | 0.671 | 0.677 |
| 125k | 75% | 72% | 56% | 55% | 0.675 | 0.680 |
| 130k | 76% | 74% | 55% | 56% | 0.676 | 0.685 |
| 135k | 78% | 76% | 55% | 57% | 0.678 | 0.688 |
| 140k | 75% | 75% | 56% | 56% | 0.679 | 0.694 |
| 145k | 75% | 75% | 53% | 56% | 0.681 | 0.700 |
| 150k | 75% | 74% | 60% | 57% | 0.687 | 0.698 |
| 155k | 75% | 75% | 60% | 58% | 0.694 | 0.692 |
| 160k | 78% | 75% | 66% | 60% | 0.695 | 0.697 |
| 165k | 77% | 75% | 64% | 59% | 0.697 | 0.696 |
| 170k | 74% | 73% | 61% | 57% | 0.697 | 0.698 |
| 175k | 72% | 72% | 59% | 57% | 0.697 | 0.700 |

**Caveats:** one seed per run; TMR shares training data with the evaluator; only 2 of the 12 order checks are validated on real motions; same learning rate for the wider projection (Adam moves it faster per step), reported rather than corrected.
