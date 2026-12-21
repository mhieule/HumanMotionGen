---
tags: [plan, experiment]
updated: 2026-11-27
source: "[[Meeting 03]] feedback + async follow-up from Simon"
---
# Plan: Tier 1–2 experiments (after Meeting 03)

## Constraints from Simon
- **Fundamentals first:** representation → flow matching vs. diffusion → learning rate. QK-norm only if training is unstable.
- Also look at: **text encoder** (too coarse?), **own captions**, and the risk that **joint angles + noise** behave badly.
- Every run ≤ **200k steps** (~10 h proxy is fine). **1 seed** by default; add seeds only for borderline results. Look for gains that are *obviously* better.
- Log to W&B with cheap metrics at each checkpoint. APG is the default sampler (re-tune the scale once per new model).

## What recent papers say (relevant findings)
| Paper                                                                                                   | Finding that matters for us                                                                                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **MotionHiFlow** (CVPR'26, [2604.23264](https://www.alphaxiv.org/abs/2604.23264))                       | GCN+TCN VAE: **4× temporal downsampling**, 22 joints pooled to **6 body-part latents**; DiT with joint RoPE; flow matching coarse→fine over scales {1/3, 2/3, 1}. Motions downsampled to 20% of frames keep R-precision → semantics live at low temporal resolution. VAE 300k steps, DiT 200k steps, lr 2e-4, step decay ×0.2 at 50%/75%.                                         |
| **MoRAE** ([2607.29180](https://www.alphaxiv.org/abs/2607.29180))                                       | Raw 263-D is **numerically rank-deficient** (89 directions < 1e-3 of the top variance) → few-step flow on raw features is poor (FID 0.25 at 5 RK4 steps vs 0.10 at 12). Any compact 32-D latent works far better (VAE 0.034–0.044, AE 0.035). **KL weight barely matters**; latent width 32 ≈ 64 > 16. Whitening the latent *hurts*.                                              |
| **Back to Raw Motion / RawMo** ([2611.32793](https://www.alphaxiv.org/abs/2611.32793))                  | No VAE needed: patch **4 frames per token**, DiT on raw 263-D. Of 9 target/loss combinations, **predict x₀ + velocity-space loss** is best (FID 0.032); ε-loss is bad (0.089–0.209). **HiNCE**: contrastive text–motion loss on x̂₀ only at high noise (τ ≤ 0.25) raises R@1 at little FID cost.                                                                                  |
| **MotionSpaceFlow** ([2609.34190](https://www.alphaxiv.org/abs/2609.34190))                             | Flow on raw 263-D with **noise source scale s = 5** instead of 1: FID 0.111 → 0.046 (67-D evaluator). Fixes the anisotropy that raw features have. x-pred beats v-pred (0.061 → 0.046). **Causal** temporal attention helps the 263-D (velocity-integrated) representation; bidirectional for absolute XYZ. Token-level text + text "refiner" beats a single CLIP vector for FID. |
| **Improving Diffusability of Motion Tokenizer** ([2611.10160](https://www.alphaxiv.org/abs/2611.10160)) | VAE latents carry spurious **high-frequency** energy that the diffusion model struggles with; fixing the tokenizer improves generation more than reconstruction suggests. → Check the latent spectrum if a VAE disappoints.                                                                                                                                                       |
| Residual gates ([2610.40914](https://www.alphaxiv.org/abs/2610.40914))                                  | REPA and dispersive loss mainly **speed up training**; useful framing for our "quality vs. training time" plots.                                                                                                                                                                                                                                                                  |

**Take-aways for us:** (1) MDM already predicts x₀, so "flow matching" for us = linear path + velocity-space loss weighting + few-step ODE sampler, not a new target. (2) Two routes to Simon's "group timesteps": a cheap one (**patchify raw frames**) and the full one (**VAE latent**, MotionHiFlow-style). Do the cheap one first. (3) "Joint angles + noise" concern has a concrete fix to try: **larger noise scale / per-representation noise**, which also answers the logit-normal question.

## Tier 1 runs (in order)
All on MDM's code base unless noted; 263-D HumanML3D; val split for decisions; 200k steps; eval every 10k steps.

| ID | Question | Runs | Expected cost | Keep if |
|---|---|---|---|---|
| **E003** | Baseline + proxy check | MDM-50 config, 200k steps, checkpoints every 10k, W&B | 1 run (~10 h) | — (reference curve; Spearman of checkpoint rankings vs. the archived long run) |
| **E004** | Flow matching vs. diffusion | (a) DDPM x₀ (= E003) · (b) FM, predict x₀, **v-loss** · (c) FM, predict v | 2 runs | FID clearly lower at equal steps, or same FID with ≤ 10 sampling steps |
| **E005** | Noise scale on raw 263-D | FM-x₀ with source scale s ∈ {1, 3, 5}; plus logit-normal t vs. uniform at best s | 3 runs | FID gain > CI; check joint artefacts visually (Simon's concern) |
| **E006** | **Group timesteps (cheap latent)** | Patchify 2 / 4 frames per token (RawMo-style), best objective from E004–E005 | 2 runs | Equal or better FID at ≥ 2× faster training/sampling |
| **E007 → renumber** (E007 is now XYZ, see [[Research - Motion representation]]) | Learning rate | {5e-5, 1e-4 (MDM), 2e-4, 4e-4} + warmup 2k, cosine decay; on the best config | 3–4 runs (can stop at 100k) | Best val FID curve; adopt for all later runs |
| **E008** | **Learned latent (MotionHiFlow-style)** | Stage 1: VAE on 263-D, 4× temporal, 6 body-part latents, KL 1e-4, 32-D; report recon FID + latent spectrum. Stage 2: DiT + FM in latent | VAE ~1 run + 1–2 gen runs | Beats E006 FID; else report why (recon cap, spectrum) |
| **E009** | Text encoder | (a) CLIP pooled (MDM) · (b) CLIP **token-level** via cross-attn / adaLN · (c) T5-base / similar token encoder | 2 runs | R-precision gain without FID loss; faster convergence |

Optional / later in Tier 1: causal vs. bidirectional attention (MSFlow says causal helps 263-D, one run), DiT + adaLN-Zero blocks, RoPE, QK-norm only if loss spikes.

**Why this order:** E004–E006 are code changes in the loss/tokeniser only (≈1 day each to implement) and answer Simon's top two questions. E008 is the most important and most expensive question; doing E006 first tells us how much of the latent gain we get "for free" and gives a strong objective/LR to reuse in stage 2.

## Tier 2 runs (on the best Tier 1 config)
| ID | Loss | Notes | Risk |
|---|---|---|---|
| **E010** | **HiNCE-style text–motion contrastive** on x̂₀ at high noise (t near pure noise only) | Use our TMR motion/text encoders (frozen). RawMo: weight 0.02, high-noise only; all-noise raises R@1 but hurts FID | TMR and the evaluator share training data → R-precision may be inflated (same caveat as best-of-N). Also report TMR-KIT / visual check. |
| **E011** | **Dispersive loss** on intermediate DiT features | No external model; cheapest Tier 2 | Small gains at our scale; judge by speed-to-FID |
| **E012** | **REPA** with TMR motion encoder (or MoRAE-style JEPA encoder) as target | Align a middle DiT block to the frozen encoder's per-frame features | Need per-frame features; TMR is sequence-level → use its token outputs |
| **E013** | Contrastive flow matching | Push predictions under different texts apart | Overlaps with E010; run only if E010 helps |
| **E014** | Geometric / FK losses (foot contact, velocity) | Targets the foot-sliding gap seen in E002 (7 vs 4.8 cm/s) | MDM paper: helps physics, can hurt FID |

## Data / captions (side track, low compute)
- **Caption quality check:** sample 100 val captions; how many are vague ("a person moves")? Quick LLM paraphrase/expansion of training captions as augmentation → one run on the best config. Do only after E009 shows whether the text side is a bottleneck.

## Evaluation tasks to finish first (from the Meeting 03 action items)
- **E-eval: how many motions does FID need?** (run before E003; ~1 h GPU). FID is an evaluation metric only, never a training loss. Training on it would just teach the model to fool the evaluator.
  - *Goal:* the smallest number of motions N whose FID **ranks models the same way** as the full protocol (1000 motions × 20 reps). For choosing between checkpoints and configs we need the right order, not exact absolute values. With small N, FID is biased upward (roughly ∝ 1/N), so values are only comparable at the same N.
  - *Pool once, subsample offline:* generating motions is the expensive part (~0.1 s per motion); evaluator features and FID are cheap. Generate ~3000 val motions for each of ~8 models whose quality is known to differ: E002 samplers (CFG 2.5, APG s4, CFG 5, APG s8, best-of-4; FID 0.37–0.85) plus 3–4 checkpoints of a training run (e.g. 20k / 50k / 100k / 200k). Real-motion statistics come from the full val split (computed once).
  - *Measure, for N ∈ {100, 200, 300, 500, 1000, 2000}* with 50 bootstrap draws each: FID mean (bias) and std; **Kendall τ** of the model ranking vs. the reference; **pair-flip rate** for close pairs (e.g. CFG 2.5 vs APG s4, ~18% FID gap); the same for R@3 and Diversity (Diversity needs ≥ 300 for its pairs).
  - *Decision rule:* smallest N with τ ≥ 0.9 and pair-flip ≤ 5% for a ~15% FID gap → use it for **in-training eval every 10k steps**, 1 rep. Full 1000 × 20 only for final test numbers. Also try fixing the text prompts and noise seeds across checkpoints (common random numbers), which should lower the variance of differences between checkpoints at no extra cost.
  - Write the result into [[Motion evaluation metrics]].
- In-training eval: FID + R@3 on 1000 val motions with a 10-step sampler every 10k steps (only possible cheaply after FM, E004).
- Keep Diversity and foot sliding in every table.

## Rough calendar (≈ 4 runs/day max at 6 h; ~2/day at 10 h)
| Week | Runs |
|---|---|
| 30.11 | E003 baseline · E004 · E005 |
| 07.12 | E006 · E007 · start E008 VAE |
| 14.12 | E008 gen · E009 · E010 |
| 21.12 (break) | Full-length run of best Tier 1+2 config; E011–E012 in parallel if a second GPU is free |
| 04.01 | Remove-one ablations; captions; Tier 3 only if time remains |

## Links
[[Meeting 03]] · [[Idea - Modernize MDM]] · [[Idea - Latent joint-angle diffusion]] · [[Latent motion diffusion]] · [[Flow matching]] · [[Prediction targets (epsilon, x0, v)]] · [[HumanML3D leaderboard]]
