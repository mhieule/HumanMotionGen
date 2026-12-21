---
tags: [meeting]
date:
course: Practical Course
with: Simon Giebenhain
---
# Meeting 07: text path closed, noise scale, motion representation

**Abbreviations:**
- **s** = noise scale. The model sees the motion divided by s, so each SNR is divided by s².
- All runs: 200k steps, seed 10, val split, EMA weights, CFG 2.5. Results use the 170k–200k window, unless noted.
- **Checks** = 18 hard prompts + 12 order prompts ("A, then B"), 10 seeds, every 5k. Pass rate is pooled.
- **Decision rule** (all runs): adopt a change only if FID, R@3 or TMR is better outside the 95% CI, and no metric is worse outside its CI.

> [!summary] TL;DR
> 1. **Text side is closed.** E005d (word tokens via cross-attention) is the default. FID 0.309, R@3 0.845, order checks 75%.
> 2. **More noise helps.** s = 2.5 (E006c) gives FID 0.227 (−27%), better TMR, jerk and floating. Test FID 0.388 → 0.239.
> 3. **One cost blocks it:** foot sliding +0.36 cm/s (val and test). The val R@3 drop (−0.012) does not show on test.
> 4. **XYZ joints (E007) fail on MDM.** FID 0.665, foot sliding 2×. We stay on 263-D.
> 5. **Next:** add a foot-contact loss on s = 2.5 (E006b). Then test causal attention (E008).

---

## 1. From Meeting 06 (Simon was absent)

- **E005b:** Qwen per-word tokens in the encoder sequence. FID 0.50 → 0.37, R@3 0.818 → 0.836. Order checks 38% → 59%.
- **E005c:** a learned projection is not better than PCA. We keep PCA.
- **New eval schedule (now in use):** checks every 5k (~40 s each), FID only at 50k/100k/150k and 170k–200k, EMA only. One run takes ~13 h, not 19.8 h.
- **Still not fixed:** counting (3 squats: 0% in all runs). Foot sliding increases a little with each text change.
- **M06 questions that are still open:** see section 5.

Full details: [[Meeting 06]].

## 2. Experiments

| Run | Motivation | Setup (one change) | Result |
|---|---|---|---|
| **E005b** | One text vector loses word order. | E005 + Qwen word tokens (PCA-512) in the encoder sequence. | ✅ FID 0.374, order checks 61%. |
| **E005c** | PCA can discard useful text information. | E005b with a learned 2560→512 projection. It starts as PCA. | ❌ Equal. Order checks −3 pts. Keep PCA. |
| **E005d** | Video models (Wan, LingBot) read text through cross-attention. | E005b, but word tokens go to a cross-attention block in each layer. | ✅ **Default.** FID 0.309, order checks 75%. |
| **E006** | 263-D is redundant. Small directions resolve only at the end of sampling. MotionSpaceFlow: FID −59% with more noise. | E005d + s = 5 (SNR ÷ 25). | ❌ FID 0.253, checks +8 pts. Foot sliding +0.97, val R@3 −0.018. |
| **E006c** | s = 5 removes all low-noise steps (see below). Feet need those steps. | E005d + s = 2.5 (SNR ÷ 6.25). | ❌ narrowly. FID 0.227. Foot sliding +0.36. |
| **E007** | Two papers report XYZ better than 263-D, with high noise. | Network predicts 22×3 joint positions, s = 5. IK converts back to 263-D for eval (floor FID 0.0004). | ❌ FID 0.665, order checks 65%, foot sliding 15.8. |

**E005d setup: word tokens through cross-attention (LingBot / Wan style)**

![[99 Attachments/meeting07/e005d_xattn.png]]

- The sequence holds only the cond token and the frames, as in stock MDM.
- Each of the 8 layers gets a new cross-attention block between self-attention and FFN. The frames are the queries. The word tokens are the keys and values.
- The word tokens are fixed context. They are the same in every layer, and the frames do not change them.
- All stock MDM weights stay unchanged. The 8 new blocks start from their own seed, so data order and other weights match E005b.

**Why the noise level matters (discrete 50-step schedule):**

| | SNR at the last step | steps with SNR > 30 |
|---|---|---|
| s = 1 | 571 | 5 |
| s = 2.5 | 91 | 2 |
| s = 5 | 23 | 0 |

Fine detail (planted feet) resolves at high SNR. Fewer high-SNR steps give more foot sliding.

## 3. Evaluation

![[99 Attachments/meeting07/runs_compared.png]]

**Test split, 200k (20 reps):**

| | E005d | E006 | E006c | E007 |
|---|---|---|---|---|
| FID ↓ | 0.388 | 0.241 | **0.239** | 0.740 |
| R@3 ↑ | 0.835 | 0.836 | **0.841** | 0.773 |
| TMR ↑ | 0.549 | **0.567** | 0.564 | 0.482 |
| Foot slide cm/s ↓ | **7.24** | 8.26 | 7.58 | 16.07 |

## 4. Key takeaways

1. **Cross-attention is the best text path.** It improves FID, R@3, TMR and order checks. Simple to keep.
2. **The noise level is the strongest lever so far.** Both s values lower FID by 18–27% and make motion smoother.
3. **More noise costs foot detail.** The cost follows the number of high-SNR steps: s = 5 +0.97, s = 2.5 +0.36 cm/s.
4. **More training does not close the foot gap.** For E006 the gap stayed at ~1 cm/s from 150k to 200k.
5. **XYZ fails for MDM with DDPM.** It learns slower, overfits after 100k, and has no contact channels. Raw-joint jerk is the only gain.
6. **Val R@3 drops did not repeat on test** (E006 and E006c). Foot sliding is the only cost that repeats.

## 5. Open questions (for Simon)

**New:**
- **Adopt s = 2.5 now?** It is better on FID, TMR, jerk and floating. It is worse on foot sliding by 0.36 cm/s (real data: 4.8). Or wait for E006b?
- **Decision rule:** should a val-only loss that does not repeat on test block adoption?
- **E006b design:** foot-contact loss on feet rebuilt in 3D, labels from the dataset contact channels, all timesteps. OK?
- **E008 (causal attention):** E005d/E006 train with `mask_frames` off. Real frames read the noisy padding. Causal attention hides it, so the two effects mix. Add a `mask_frames`-only control?
- **Second seed** for the winner before we build more on it?

**From Meeting 06 (no answer yet):**
- Eval schedule: OK, or FID even less often?
- Continue the best run to 400k?
- Build a validated order-check set from two-event captions?
- Counting is 0% in all runs: data, clip length, or model?

## 6. Plan for the holiday (Dec 22 – Jan 4)

**Vision (motion representation):** stay on 263-D. Set the noise level (s ≈ 2.5). Fix foot detail with a loss. Then add structure priors (causal attention, patches). A learned latent comes last.

**Literature → what we adopt:**

| Source | Idea | Our use |
|---|---|---|
| MotionSpaceFlow (2609.34190) | Noise scale. Causal attention for 263-D (FID 0.067 → 0.046). | E006/E006c done. E008. |
| LNMM (2611.38246) | x₀ prediction. MDM on raw joints fails (FID 1.56). | We use x₀. E007 confirms. |
| MDM, PIAE (2611.28922) | Foot-contact loss. Explicit contact channels. | E006b. |
| RawMo (2611.32793) | 4 frames per token on raw 263-D. | E009: ~4× fewer tokens, faster runs. |
| MoRAE (2607.29180) | Small learned latent (32-D). | Stretch: read and test reconstruction only. |

**Plan (~13 h per run, one run per day):**

| When | Run | Keep if |
|---|---|---|
| Dec 22–23 | **E006b:** E006c + foot-contact loss. Measure λ first on the E006c checkpoint. | Foot sliding ≤ E005d, nothing else worse → new default. |
| Dec 24–26 | **E008:** causal self-attention on the new default. Optional `mask_frames` control. | Decision rule vs the default. |
| Dec 27–30 | **E009:** 4-frame patches on the winner. | Equal FID, ≥ 2× faster training. |
| Dec 31 – Jan 4 | Second seed of the winner. Write-up. Stretch: latent reading. | — |

## Notes

## Decisions

## Action items
- [ ]

---
*Reproduce:*
- Figure: `scripts/meeting07_figure.py`
- Reports: `experiments/text_xattn/RESULTS.md`, `experiments/noise_scale/RESULTS.md`, `experiments/noise_scale/RESULTS_E006c.md`, `experiments/xyz_rep/RESULTS.md`
- Research note: [[Research - Motion representation]]
