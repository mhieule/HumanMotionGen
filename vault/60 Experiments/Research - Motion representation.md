---
tags: [research, representation, plan]
created: 2026-12-16
status: proposal
---
# Research: which motion representation (and recipe) to try next

**Question.** After the text side closed with [[E005 - Qwen text encoder|E005d]] (Qwen per-word tokens, PCA-512, cross-attention), what should the motion side try? The aim is proven gains that fit our setup: MDM 8×512 transformer, DDPM with 50 steps, x₀ prediction, 200k steps, lean eval, one GPU.

**Short answer.** Two cheap changes have the best evidence. Do them in this order:
1. **Shift the noise level up** (noise scale s ≈ 5, which equals a shifted SNR schedule) on our 263-D. It is a one-line change.
2. **Switch to absolute 3D joint positions (XYZ)**, using the shifted noise and bidirectional attention. MDM's attention is already bidirectional.

The remaining options go after these: causal attention (only if we stay on 263-D), 4-frame patches, flow matching with a v-loss, and a compact learned latent (the stretch goal).

---

## 1. What the nature of motion implies (condensed)

| Property of motion | Evidence | What it means for us |
|---|---|---|
| **Lies on a low-dimensional manifold.** The skeleton fixes bone lengths, and joints move together. | MoRAE: the 8 leading directions of a 32-D latent hold 68% of the cross-joint coordination. On our data, local XYZ needs 10 PCs for 90% of the variance and 23 for 99%; 263-D needs 43 and 123. JiT (images) and Less Noise More Motion (LNMM): x-prediction wins on manifold data. | **Predict the clean motion (x₀).** MDM already does, so we already have the biggest single recipe win. The open knobs are the noise level and the representation. |
| **The 263-D vector is redundant and rank-deficient.** Positions, 6D rotations and velocities all encode the same joints. | MoRAE: 89 directions carry <10⁻³ of the top variance, and the condition number is 7.8·10⁵. **Our measurement** (1500 train clips, MDM Mean/Std): 117 such directions, condition number 1.4·10⁶. Low-variance directions are resolved only at the very end of sampling. | We need either more noise at the data end (noise scale), a less redundant representation (XYZ or 67-D), or compression into a latent. This hurts few-step samplers most: in MoRAE, raw 263-D gets FID 0.25 with 5 RK4 steps and 0.099 with 12. Our 50 steps soften it. |
| **Strong anisotropy.** A few directions hold almost all the variance. | **Our measurement:** in global XYZ, **2 PCs hold 90% of the variance**: root translation in x/z dominates. Without root x/z, 10 PCs are needed. MotionSpaceFlow (MSFlow): with unit noise (s = 1), XYZ gets FID 0.144; with s = 5 it gets 0.038. LNMM: **MDM on raw joints = 1.557** vs 0.410 on 263-D. | **Never switch to XYZ without the noise fix.** With unit noise the small local-pose directions are drowned out and the travel directions dominate the loss. This is the likely reason MDM on raw joints fails. |
| **Incremental vs absolute coordinates.** 263-D stores root velocity, which must be integrated; errors accumulate along the path. | MSFlow: 263-D gets FID 0.046 with causal attention and 0.067 with bidirectional. XYZ gets 0.038 bidirectional and **1.563 causal**. PIAE: root and yaw velocity errors dominate the global position error (49.6 → 8.9 mm when they are kept explicitly). | Pick the attention to fit the representation: causal for 263-D, bidirectional for XYZ. When compressing time, keep the root velocities explicit. |
| **Semantics are low-frequency.** | **Our measurement:** 94% of the temporal energy of normalised 263-D is ≤ 2 Hz; for XYZ it is 98.8%. The velocity and contact channels are the high-frequency part (88% and 79% ≤ 2 Hz). MotionHiFlow: motions cut to 20% of their frames keep R-precision. DiMoT: VAE latents gain spurious high frequencies that hurt diffusion. Frequency-aware T2M: DCT gains on SALAD latents, FID 0.076 → 0.052. | Temporal patches (4 frames per token) lose little. A learned latent must stay low-frequency, so check its spectrum. Don't penalise high frequencies across the board, because that kills fast moves. |
| **FID does not see jitter.** | LNMM: two models with similar FID have Jerk 62 vs 120, against 49 for real motion. Back to Basics: positions "pop", rotations "freeze" or drift. | **Add a jerk metric and a bone-length metric to every eval.** This matters for XYZ, where bone lengths are not enforced. |
| **The evaluator favours the redundant channels.** | MARDM: the 263-D evaluator (Guo) leans on redundant features, so they introduced a 67-D evaluator. MSFlow reports XYZ as 0.038 with the 67-D evaluator and 0.050 with the 263-D one. | Keep the 263-D evaluator as the headline so results compare with E003–E005d. Measure the **round-trip floor** (GT → XYZ → 263-D → evaluator) before comparing XYZ runs. |

## 2. Evidence table: controlled comparisons only (same paper, same generator)

| Paper (evaluator) | Comparison | FID |
|---|---|---|
| **MotionSpaceFlow** 2609.34190 (67-D; 68M, 8×512) | 263-D, s = 1 → s = 5 (causal) | 0.111 → **0.046** |
|  | XYZ, s = 1 → s = 5 (bidirectional) | 0.144 → **0.038** |
|  | XYZ: x-pred vs v-pred | **0.038** vs 0.249 |
|  | XYZ on the 263-D evaluator | 0.050 |
| **Less Noise More Motion** 2611.38246 (67-D; ACMDM-S DiT 39M) | raw joints: x-pred + v-loss + logit-normal / v-v / x-v uniform | **0.087** / 0.149 / 0.134 |
|  | redundant 263-D: best (x-x) / v-v / x-v | 0.272 / 0.399 / 0.513 |
|  | AE latent: v-v / x-v logit-normal | 0.142 / 0.571 |
|  | MDM architecture: 263-D / raw joints | 0.410 / **1.557** |
| **RawMo** 2611.32793 (263-D) | raw 263-D, 4-frame patches, plain transformer, x-pred + v-loss (ε-pred fails, ~62) | 0.035 |
|  | full model (body-region tokens + refinement head + HiNCE) | 0.032, R@1 0.615 |
| **MoRAE** 2607.29180 (263-D; DiT 58M, 5 RK4 steps) | raw 263-D (12 steps) / AE-32 / VAE-32 / JEPA latent-32 | 0.250 (0.099) / 0.035 / 0.038 / **0.025** |
|  | whitening the latent | 0.025 → 0.041 (worse) |
| **PIAE** 2611.28922 (MotionHiFlow evaluator) | 8× temporal AE without vs with explicit root/height/contact "carrier" | 0.506 → **0.163** |
| **KTH "image diffusion"** 2610.14254 (67-D) | joint × time image, ResNet-18 VAE, SiT; with vs without ImageNet init | 0.106 vs 0.145 (SiT-L 0.089) |
| **Back to Basics** 2512.04499 (HumanAct12, MDM) | v-loss: joint positions vs 6D rotations | **27.9** vs 49.3 |
|  | x₀ (MDM): positions vs 6D vs rotation matrices | 38.6 / 36.4 / 34.5 (about equal) |

Notes:
- **Two different evaluators.** Numbers from different papers are not comparable. Only the within-paper deltas matter.
- **Conflict on 263-D.** LNMM finds x-loss best on 263-D (0.272) and v-loss worse. RawMo finds x-pred + v-loss best (0.035), but with patches and a different backbone. The loss weighting on 263-D is therefore **not settled**, so flow matching with a v-loss is a lower priority for us.
- **The two XYZ-vs-263 comparisons agree on direction.** MSFlow: 0.038 vs 0.046. LNMM: 0.087 vs 0.272. Both need the right recipe: x-pred and more noise.

## 3. Lessons from image and video generation, and how they map to motion

| Image/video result | Motion analogue |
|---|---|
| **JiT** (Li & He 2025): on high-dimensional pixels, x-prediction works and ε/v-prediction fails, because data lie on a manifold. | MDM's x₀ target is already right. Keep it in every experiment. |
| **SD3 resolution shift / noise schedules**: higher-dimensional or more redundant data need a lower SNR (more noise). | Noise scale s = 5 on motion is exactly an SNR shift of 1/s² (log-SNR −3.2). |
| **RAE / representation autoencoders**: diffuse in a semantic encoder's space; the generator needs width ≥ token dim plus a dimension-aware noise shift. | MoRAE is the motion version: frozen JEPA features compressed to 32-D; best FID on HumanML3D. Uncompressed features fail, because they are rank-deficient. |
| **Diffusability / spectrum matching** (Skorokhodov 2025, Spectrum Matching 2603.14645): latents must have a data-like, low-frequency spectrum. | DiMoT and Frequency-aware T2M both confirm this for motion. If we train a latent, check its temporal spectrum before generating. |
| **Patchify in DiT/JiT**: big patches are fine when predicting x. | RawMo: 4 frames per token on raw 263-D works, and is 4× fewer tokens. |
| **REPA / HiNCE-style auxiliary losses** | Second-tier: they mostly speed up training or lift R@1, and our TMR shares data with the evaluator. |

## 4. Options ranked (evidence × cost × fit to our code)

| Rank | Option | Evidence | Cost on our code | Main risk |
|---|---|---|---|---|
| **1** | **Noise scale s on 263-D** (recipe, not representation) | MSFlow 0.111 → 0.046; matches the SD3 shift | 1 line: normalise by `s·Std` instead of `Std` | Was shown with flow matching, not DDPM-cosine; the equivalence holds in SNR terms. |
| **2** | **Absolute XYZ (22×3) + s = 5 + bidirectional** | MSFlow 0.038 (best); LNMM 0.087 vs 0.272; Back to Basics: positions best | Data loader on `new_joints`, shared-axis norm, XYZ → 263-D (IK) for eval; MDM already has `data_rep='xyz'` | Bone-length drift, foot contacts derived from thresholds, round-trip loss in the 263-D eval |
| 3 | **Causal self-attention on 263-D** (only if XYZ loses) | MSFlow 0.067 → 0.046 | Attention mask; the text token stays visible | Interacts with the noise scale; only one paper |
| 4 | **4-frame patches** on the winner | RawMo 0.035; MotionHiFlow: semantics survive 5× downsampling | Input/output linear layers | Lengths not divisible by 4 need padding; possible jitter at patch edges |
| 5 | **Flow matching + v-loss + logit-normal** | LNMM / RawMo best on raw joints; conflicting on 263-D | Loss and sampler rewrite | Gains may be absorbed by s; conflicting evidence |
| 6 (stretch) | **Compact per-frame latent (AE-32, then MoRAE-style JEPA)** | MoRAE: AE-32 0.035, JEPA 0.025 vs raw 0.099–0.25 | Two or three training stages | Reconstruction floor; mostly helps few-step sampling, which we don't use |
| ✗ | **Rotations (6D / SMPL, Simon's joint-angle idea)** | Only competitive with x₀ + FK losses; drift/freezing; no text-to-motion SOTA uses them | FK layer, new evaluator path | Weakest evidence. Revisit only if a downstream user needs rotations (robot/SMPL); then use x₀ + FK loss + noise shift. |
| ✗ | **Temporal-compression VAE, image-format (KTH), frequency modules** | Positive, but tied to their own latent pipelines | High | Not a clean test of representation on MDM |

## 5. Proposed experiment sequence

Common to all runs:
- **Base: E005d** (Qwen tokens + PCA-512 + cross-attention), MDM 8×512, DDPM 50, x₀, CFG 2.5, seed 10, 200k steps.
- Lean eval: checks every 5k, FID at 50k/100k/150k and the 170–200k window, test at 200k.
- **New in every eval:** Jerk (mean |third difference| of joint positions), bone-length std, foot skate, penetration.

| ID (proposed) | What | Runs | Keep if |
|---|---|---|---|
| **E006-0** (no training, ~1 h) | (a) **Round-trip floor**: GT 263-D → XYZ (`recover_from_ric`) → 263-D (`process_file`, IK) → evaluator FID/R-prec vs GT. (b) Jerk and bone-length of GT, E003 and E005d. (c) Save the spectrum script (§1) as a tool. | — | Round-trip FID ≪ 0.3 (otherwise XYZ must be judged on the 67-D evaluator) |
| **E006** | Noise scale on 263-D: **s = 5** (and s = 2.5 if GPU time allows) | 1–2 | Window FID beats E005d beyond its CI, R@3 not worse, jerk not worse |
| **E007** | **XYZ** global positions, shared-axis norm, best s from E006 (default 5), bidirectional; eval via IK → 263-D | 1 (+1 at s = 1 as a control if time allows) | FID ≤ E006 after subtracting the round-trip floor; bone-length std small; visual check |
| E008 | If E007 loses: **causal attention** on 263-D + s. If E007 wins: skip. | 0–1 | FID gain beyond CI |
| E009 | **4-frame patches** on the winner (speed + quality) | 1 | Equal FID at ≥ 2× faster training |
| E010 (stretch) | **AE-32 per-frame latent** (KL 1e-4, no temporal compression, root kept explicit), then the generator; JEPA encoder only if AE-32 helps | 2–3 | Beats the winner; latent spectrum low-frequency |

About 5–6 runs of ~10 h each, so roughly one week of GPU time for E006–E009.

**Why this order.**
- E006 changes only the noise level, so it isolates the "anisotropy" fix on the representation we already have.
- E007 then answers the representation question with the fix already in place. Without it, XYZ is expected to fail: LNMM's MDM-on-joints gets 1.557.
- Causal attention only matters if we stay on 263-D.
- Patches and the latent are efficiency or stretch work on top of the winner.

## 6. Open points
- These IDs replace the old E004–E009 in [[Plan - Tier 1-2 experiments]]. That plan predates the E005 text series; renumber it if this plan is adopted.
- The 67-D evaluator (MARDM) could be downloaded as a second opinion for XYZ. It is cheap, but it changes what "FID" means in the tables.
- In DDPM terms, s should be implemented as a data scale: normalise by `s·Std`. Check that MDM's clamp/guidance code has no hard-coded unit-scale assumption.

## Sources
MSFlow [2609.34190](https://www.alphaxiv.org/abs/2609.34190) · LNMM [2611.38246](https://www.alphaxiv.org/abs/2611.38246) · RawMo [2611.32793](https://www.alphaxiv.org/abs/2611.32793) · MoRAE [2607.29180](https://www.alphaxiv.org/abs/2607.29180) · Back to Basics [2512.04499](https://www.alphaxiv.org/abs/2512.04499) · PIAE [2611.28922](https://www.alphaxiv.org/abs/2611.28922) · DiMoT [2611.10160](https://www.alphaxiv.org/abs/2611.10160) · Frequency-aware T2M [2611.35805](https://www.alphaxiv.org/abs/2611.35805) · KTH image diffusion [2610.14254](https://www.alphaxiv.org/abs/2610.14254) · MotionHiFlow [2604.23264](https://www.alphaxiv.org/abs/2604.23264) · JiT (Li & He 2025) · RAE [2510.11690](https://www.alphaxiv.org/abs/2510.11690) · Spectrum Matching [2603.14645](https://www.alphaxiv.org/abs/2603.14645)

## Links
[[Motion representations]] · [[Plan - Tier 1-2 experiments]] · [[Prediction targets (epsilon, x0, v)]] · [[Latent motion diffusion]] · [[Idea - Latent joint-angle diffusion]] · [[Techniques from image-video gen for motion]] · [[Motion evaluation metrics]]
