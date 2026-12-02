---
tags: [meeting]
date:
course: Practical Course
with: Simon Giebenhain
---
# Meeting 04: Tier 1–2 plan and evaluation budget

## Constraints
- Runs ≤ **200k steps** (~10 h), **1 seed** (more only if borderline); keep only clearly better changes.
- Sampler fixed to **APG** (scale re-tuned once per new model).
- Order: representation → flow matching vs. diffusion → learning rate; QK-norm only if unstable.

## 1. Evaluation budget (E-eval, first, ~1 h GPU)
- Question: smallest number of motions N whose FID **ranks models** like the full protocol (1000 × 20 reps).
- Method: generate ~3000 val motions once for ~8 models of known quality (E002 samplers + training checkpoints); subsample N ∈ {100 … 2000} offline, 50 draws each.

## 2. Some findings from recent papers
- **Raw 263-D is badly conditioned** (at least for JEPA style) (MoRAE): any compact 32-D latent beats raw features clearly.
- **Cheap "group timesteps":** 4 frames per token, no VAE (RawMo).
- **Text:** per-word text features beat a single CLIP vector.

## 3. Run order
| ID                           | Question                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E003                         | Baseline, full steps, proxy check -> DONE                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| E004 (motion representation) | 2 or 4 frames per token, MotionHiFlow-style                                                                                                                                                                                                                                                                                                                                                                                                                                   |
|                              | 263-D vs 32-D latent; joint angle vs full normal coord                                                                                                                                                                                                                                                                                                                                                                                                                        |
|                              | VAE latent                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| E005 (text representation)   | Text encoder: CLIP vector vs. per-word CLIP vs. T5 vs Qwen Embedding<br><br>**Save time: CLIP vs QWEN (Get some interesting motions, look at what Qwen produces as motion descriptions, compare with the actual motion to check for visual artifacts)**<br><br>Arch tweak: cross-attention or self-attention with condition token encoded and prepened<br><br>Look at LingBot for inspriration on how to incorporate the condition/tweak<br>unified input formulation + MMDiT |
| E006                         | Flow matching vs. diffusion                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| E007                         | Learning rate {5e-5 … 4e-4}                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| E009                         | Logit-normal timesteps (maybe the scheduling of noise in motion is diff to image/video space) -> find out if the high-level steps are important or the lower level. Make inference (x_0) after X steps to see if earlier steps are important (how important) -> inference on local hardware to save time while on the lab PC training -> strategic<br><br>Mainly depends on the domain, but probably also on VAE or not or represenations                                     |
|                              |                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| E010–E014                    | Tier 2: contrastive text loss (high noise only), dispersive, REPA (TMR), contrastive FM, foot-contact losses                                                                                                                                                                                                                                                                                                                                                                  |
|                              |                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |

Look into the trained model with difficult prompts

## Notes

## Decisions

## Action items
- [ ] E-eval: pick N and evaluation schedule
- [ ] E003 baseline run with in-training eval
- [ ] E004–E005
