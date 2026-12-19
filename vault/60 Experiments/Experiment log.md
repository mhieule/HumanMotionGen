---
tags: [experiments, index]
---
# Experiment log

![[Experiments.base]]

## Conventions
- **One note per experiment**, named `E### - short name` (template *Experiment*). A sweep can be one note with a results table.
- **Status:** `planned` · `running` · `done` · `failed` · `abandoned`
- Record the **git commit** and the **config file**, so every row can be reproduced.
- **Change one thing per run** against a named reference run (`baseline:` property).
- Put videos and plots in `99 Attachments/E###/` and embed the best ones in the note.

## Standard evaluation (keep it fixed)
- Dataset and split: HumanML3D test → [[HumanML3D]]
- Evaluator: ☐ 263-D (Guo) ☐ 67-D (MARDM). **Decide once** → [[Motion evaluation metrics]]
- Sampling: **MDM's default sampler** (DDPM ancestral, CFG scale 2.5, the model's own number of diffusion steps). Other samplers (Tier 0: APG, best-of-N) are deferred to the end of the semester (decision 2026-11-16) → [[E002 - Inference-time guidance on MDM (Tier 0)]]
- Weights: raw and EMA reported side by side ([[E003 - MDM-50 baseline training run]])
- Visual set: 8 fixed prompts × 3 seeds, plus the denoising trajectory for 2 prompts → [[Training loss vs sample quality]]

## Results table (copy the headline numbers here)
| ID | Change vs. baseline | FID ↓ | R-Prec top-3 ↑ | MM-Dist ↓ | Diversity → | Steps | Verdict |
|---|---|---|---|---|---|---|---|
| E001 | MDM reproduction | | | | | | |
| E002 | Sampler only: APG scale 4, η=0 (vs. CFG 2.5) | 0.463 (base 0.567) | 0.753 (0.750) | 3.310 (3.338) | 9.70 (9.84) | 50 | ✅ free −18% FID; not adopted for now (default sampler kept, Tier 0 deferred) |
| E002 | Sampler only: APG + best-of-4 (TMR verifier) | 0.374 | 0.805 | 2.977 | 9.77 | 50 ×4 | ⚠️ 4.6× cost; R@3 above real data → verifier/evaluator overlap |
| E002 | Sampler only: interval CFG (steps 8–49) | 0.593 | 0.752 | 3.343 | 9.84 | 50 | ❌ no gain |
| E003 | MDM-50 baseline, released recipe, 750k steps (running since 2026-11-14) | | | | | 50 | 🔄 learning curves + proxy length; found faulty attention kernel on the lab PC |
| [[E005 - Qwen text encoder\|E005]] | Text vector: Qwen3-Embedding-4B (PCA-512) instead of CLIP, 200k steps vs E003 at 200k (val window 170–200k, EMA) | 0.501 (E003 0.691) | 0.818 (0.768) | 2.895 (3.149) | 10.51 (10.56) | 50 | ✅ better text match and FID; foot sliding +0.19 cm/s → `experiments/text_encoder/RESULTS.md` |
| E005b | E005 + Qwen per-word tokens (PCA-512) in the encoder sequence, 200k steps vs E005 (val window 170–200k, EMA) | 0.374 (E005 0.501) | 0.836 (0.818) | 2.781 (2.895) | 10.42 (10.51) | 50 | ✅ decision rule met; order prompts 38% → 59% → [[Meeting 06]], `experiments/text_tokens/RESULTS.md` |
| E007 | XYZ joint positions (22×3) + s=5 on E006's text path (E005d + noise scale 5), 200k steps, vs E006 (representation) and E005d (decision); started 2026-12-19 | | | | | 50 | 🔄 running → `experiments/xyz_rep/`, design `docs/superpowers/specs/2026-12-19-e007-xyz-representation-design.md` |
