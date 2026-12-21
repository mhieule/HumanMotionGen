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
| E005c | E005b + learned text projection (starts as PCA), 200k steps vs E005b (val window 170–200k, EMA) | 0.368 (E005b 0.374) | 0.836 (0.836) | 2.760 (2.781) | 10.42 (10.42) | 50 | ❌ no FID/R@3 gain; order checks −3.3 pts and TMR −0.012 → keep PCA; `experiments/text_proj/RESULTS.md` |
| E005d | E005b with word tokens via cross-attention in every layer (instead of in the encoder sequence), 200k steps vs E005b | 0.309 (E005b 0.374) | 0.845 (0.836) | 2.732 (2.781) | 10.36 (10.42) | 50 | ✅ adopted: **current default**; foot slide −0.14 cm/s → `experiments/text_xattn/RESULTS.md` |
| E006 | E005d + noise scale s=5 (every SNR ÷ 25), 200k steps vs E005d | 0.253 (E005d 0.309); test 0.241 (0.388) | 0.826 (0.845); test 0.836 (0.835) | 2.769 (2.732) | 10.20 (10.36) | 50 | ❌ FID −18%, TMR, checks +8 pts, jerk better; rejected on val R@3 −0.018 (test ≈); foot slide +0.97 cm/s → `experiments/noise_scale/RESULTS.md` |
| E006c | E005d + noise scale s=2.5 (every SNR ÷ 6.25), 200k steps vs E005d | 0.227 (E005d 0.309); test 0.239 (0.388) | 0.832 (0.845); test 0.841 (0.835) | 2.725 (2.732) | 10.22 (10.36) | 50 | ❌ narrowly: FID −27%, TMR, jerk, floating better; foot slide +0.36 cm/s (val and test) and val R@3 −0.012 (test ≈). Beats E006 on nearly everything; base for E006b (foot-contact loss) → `experiments/noise_scale/RESULTS_E006c.md`, design `docs/superpowers/specs/2026-12-20-e006c-noise-scale-2.5-design.md` |
| E007 | XYZ joint positions (22×3) + s=5 on E006's text path, 200k steps vs E006 (representation) and E005d (decision) | 0.665 (E006 0.253); test 0.740 (0.241) | 0.771 (0.826) | 3.231 (2.769) | 9.93 (10.20) | 50 | ❌ worse on FID, R-prec, TMR, order checks (−19 pts), foot slide (2×), floating; only raw-joint jerk better. XYZ line closed → `experiments/xyz_rep/RESULTS.md` |
