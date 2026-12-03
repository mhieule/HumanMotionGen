---
tags: [experiment]
id: E005
date: 2026-12-03
status: running
model: MDM
dataset: HumanML3D
representation: 263-D
target: x0
baseline: "E003 at the same steps (CLIP ViT-B/32)"
commit: "see mdm_assets/save/E005_qwen4b_text/code_snapshot/commit.txt"
config: "experiments/text_encoder/run_e005.sh"
gpu_hours: 
fid: 
r_precision_top3: 
---
# E005: Qwen3-Embedding-4B instead of CLIP as MDM's text vector

## Question / hypothesis
Does a stronger text embedding make MDM follow the text better? The training-free probe (`experiments/text_probe/RESULTS.md`) showed CLIP-as-MDM-uses-it separates only **6%** of contrastive caption triples (left/right, counting, order, direction, speed), while Qwen3-Embedding-4B separates **73%** and predicts motion latents better (R@1 0.72 vs 0.58). Expected: better R@3 and better left/right and counting checks, FID about equal.

## Setup
- **Only the text vector changes.** Same recipe, seed, data order and starting weights as [[E003 - MDM-50 baseline training run]]. 200k steps (≈ 10 h), compared with E003 at the same steps (E003's 200k is our proxy length, [[Meeting 05]]).
- **Option C (decided 2026-12-03):** Qwen's 2560-D caption vector → L2-normalised → PCA to 512 (fitted on training captions, 95.8% of the variance) → scaled to CLIP's mean length (10.16). It goes into MDM's unchanged 512→512 text layer, so the layer, its starting weights and its learning speed are exactly E003's. The 512-D version keeps the probe's 73%.
- Embeddings are precomputed once for all 55,870 captions and the visualization prompts: `mdm_assets/text_store/` (CLIP, Qwen raw 2560-D, Qwen PCA-512; each with a hash manifest). Code: `experiments/text_encoder/`.
- **Checks passed before the run** (24/24, `mdm_assets/text_store/gates.json`):
    - Same start: bit-identical to a stock build and to E003's initialization; random streams untouched.
    - CLIP store equals live CLIP exactly.
    - Fed CLIP, the new code path trains **bit-identically** to stock MDM over 200 steps.
    - Every training, val and test caption is in the store.
    - An E005 checkpoint can't be evaluated by mistake as a CLIP model (and the reverse).
- Evaluation: same queue as E003 (val, raw + EMA, CFG 2.5 every 5k to 50k, then every 10k; APG every 50k; held-out loss). Test split at 200k for both runs. 18 prompts × 10 seeds at 25k…200k, paired with E003's.
- Design: `docs/superpowers/specs/2026-12-03-e005-qwen-text-encoder-design.md`.

## Predictions (written before the run)
- R@3 up; FID about equal; Diversity and foot sliding unchanged.
- Right-leg kick check up clearly (E003 ~35–40% at 175–225k); counting (3 squats, 3 jumps) up (E003 0% / ~25%).
- Sit-then-stand unchanged (~10%): order is weak in every pooled vector (probe 10%).
- Keep Qwen if R@3 or the kick/counting checks improve beyond their CI and FID is not worse beyond its CI.

## How to check (any time)
```bash
experiments/text_encoder/status.sh          # sessions, step/ETA, loss vs E003, eval queue, latest metrics side by side
tmux attach -t e005-train                    # live training (detach: Ctrl-b d)
# TensorBoard, E003 and E005 overlaid: http://localhost:6007
experiments/text_encoder/run_e005.sh         # after a reboot: resumes everything, skips finished work
```
When the run is done (file `mdm_assets/save/E005_qwen4b_text/DONE`), the full comparison is in `experiments/text_encoder/RESULTS.md` with `plots/compare.png`.

## Results
_Pending: training started 2026-12-03 ~02:10; done ≈ 12:30 incl. evaluation._

## Observations

## Conclusion / next
- **Follow-up (not in E005): use Qwen's full 2560 dimensions.** Option A: widen the text layer to 2560→512 with the input scaled to CLIP's starting strength (the layer then learns ~5× faster under Adam). Option B: as A, plus that layer's learning rate × 512/2560. The raw 2560-D store is already built (`mdm_assets/text_store/qwen3-emb-4b/raw`).
- Caveats: one seed per run; TMR shares training data with the benchmark evaluator; Qwen reads full captions while MDM's CLIP truncates 16% at 20 tokens.
