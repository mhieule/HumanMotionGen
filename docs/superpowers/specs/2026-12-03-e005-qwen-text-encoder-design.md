# E005: CLIP vs. Qwen3-Embedding-4B as MDM's text encoder

Status: **approved** (option C) · 2026-12-03

## Intent

Find out whether a stronger text encoder fixes what the E003 baseline gets wrong. The Meeting 05 checks showed failures that do not improve with training length: counting (3 squats: 0–10%), left/right in a combined prompt (right-leg kick: 30–50%, chance level), sit-then-stand (~10%). The training-free probe (`experiments/text_probe/RESULTS.md`) showed CLIP's sentence vector barely separates these concepts (6% of minimal-pair triples pass), while Qwen3-Embedding-4B does (73%), and Qwen-4B's vector predicts motion better than CLIP's (linear-probe R@1 0.718 vs. 0.584).

The experiment trains MDM once with Qwen's vector in place of CLIP's and compares it with E003 at 200k steps. **The only difference to E003 must be the text vector** (and the one layer that reads it), so that any change in results can be attributed to the encoder.

## Goals, non-goals, anti-goals

- **Goals:** one 200k-step run (E005) that differs from E003 only in the text vector; a stored, versioned, verified Qwen-4B embedding for every HumanML3D caption, reusable by later runs; checks that prove the separation *before* the 10 h run starts; a comparison with E003 judged against predictions written down beforehand.
- **Non-goals:** per-word text features or cross-attention (a later, separate E005b: it changes the architecture); tuning the Qwen instruction; a second seed; a new CLIP run (decided: compare against the existing E003).
- **Anti-goals:** any change to E003's recipe besides the text vector (architecture, LR, batch, schedule, sampler, data); a different random stream than E003 (different start weights, data order, noise); a text-input scale different from CLIP's that could explain an effect on its own; a run whose embeddings cannot be traced to an exact model revision and file.

## Constraints

- Lab PC: one RTX 5070 Ti (16 GB). The faulty memory-efficient attention kernel must stay disabled in every script (`torch.backends.cuda.enable_mem_efficient_sdp(False)`).
- `baselines/mdm` is not tracked by git: MDM itself is not edited; changes live in `experiments/` and patch MDM at import, like `train_instrumented.py` and `scripts/fixed_attention.py` already do.
- MDM's venv has transformers 4.46 (too old for Qwen3). Qwen is only needed to *build* the store, using the side install `mdm_assets/pylibs_qwen` (transformers 4.53.3); training and evaluation only read the stored array.
- Simon: runs ≤ 200k steps, 1 seed, keep only clearly better changes.
- The GPU throughput test (`experiments/throughput/`) is still waiting in tmux and will start once the GPU is idle for 5 min; it must be resolved (run or killed) before E005 starts, or it will share the GPU with E005.

## Approaches

**Baseline for the comparison**
- **A. Existing E003, one new run (chosen by Hieu).** 10 h. Separation is proven by the checks below instead of by a second run.
- B. Also re-run CLIP through the new code. Fully shared code path, +10 h. Not chosen.

**Where the change lives**
- **Extension module in `experiments/` that patches MDM at import (chosen, the only sensible fit).** Versioned in our repo, MDM stays untouched, same pattern as the existing harness, and a run without the flag is byte-for-byte stock MDM.
- Editing `baselines/mdm` directly: not versioned (git-ignored), and E003's code would silently differ from the code that trained it.
- Vendoring MDM into the repo: large, and unnecessary for one swapped layer.

## Design

### 1. The embedding store (built once, reused)

`experiments/text_encoder/build_store.py` writes, under `mdm_assets/text_store/` (git-ignored like datasets and checkpoints; the script and manifest format are versioned):

| Directory | Contents | Used by |
|---|---|---|
| `qwen3-emb-4b/raw/` | Qwen3-Embedding-4B, full 2560-D, raw last-token vectors (float32, ≈ 572 MB) | source for every Qwen variant; kept for the full-size follow-up |
| `qwen3-emb-4b/pca512/` | **the E005 input:** 512-D vectors derived from `raw` (see 2), float32, plus `transform.npz` | E005 training and evaluation |
| `clip-vitb32-mdm/` | CLIP exactly as MDM computes it (ViT-B/32, 20-token truncation, fp16 model, `.float()` output) | the checks (G2, G4) and the CLIP reference norm |

- **Captions:** every distinct caption string in `HumanML3D/texts/*.txt` (all splits, mirrored `M*` files included; 55,864 strings), exactly as MDM's loader returns them (first `#`-field, unchanged), plus the texts of `experiments/visualize/prompts.json`.
- **Qwen encoding** (as in the probe and the model card): revision `5cf2132abc99cad020ac570b19d031efec650f2b`, bf16, no instruction, left padding, last-token hidden state. Captions sorted by token length and encoded in fixed batches, so a rebuild reproduces the file.
- **Every directory has** `embeddings.npy` `[N, D]`, `captions.json` (row i ↔ caption i) and `manifest.json`: encoder id and revision, dtype, pooling, instruction, transformers/torch versions, N, D, sha256 of `embeddings.npy`, build date, and for derived variants the source directory's sha256 and the transform.
- **Append-only extras:** prompts added later for visualization go to `extra_embeddings.npy`/`extra_captions.json`, never into the main files, so the hash a run pinned stays valid. Training and benchmark evaluation never read extras.

### 2. The model input for E005: Qwen compressed to CLIP's size (option C)

Chosen 2026-12-03 over feeding all 2560 dimensions (options A/B below), because it makes the text layer **exactly E003's**: same shape (512 → 512), same number of weights, same starting weights, same learning dynamics. The only difference between the two runs is the 512 numbers fed in.

**Transform (computed once, from training captions only, stored in `transform.npz`):**
1. L2-normalise each raw 2560-D Qwen vector (the model card's usage; length varies only ~1% between captions).
2. PCA on the normalised **training-split** vectors (mean-centred for fitting): keep the top 512 directions `W` (2560 × 512).
3. Project **without centring**: `y = x̂ · W`. Not centring keeps "no caption" (the zero vector used for classifier-free guidance) clearly apart from an average caption, as it is with CLIP, whose vectors also have a large common offset.
4. Multiply by one constant so the mean length over training captions equals CLIP's mean length (≈ 10.17, from the CLIP store). Same input length + same layer + same optimizer = same starting strength and learning speed as E003.

**Measured before the run** (`experiments/text_probe/`): the 512-D version keeps 95.9% of the variance, passes the same 73% of the concept triples as full-size Qwen (identical in every category; CLIP: 6%), and its motion probe R@1 is 0.689 (full Qwen 0.717, CLIP 0.584).

**Future direction (not in E005):** use all 2560 dimensions. Option A: L2-normalise, scale to CLIP's starting strength (`‖x‖ = 10.17·√5`), widen `embed_text` to 2560 → 512 with its own random generator; the text layer then learns ~5× faster than CLIP's under Adam. Option B: as A, plus that layer's learning rate × 512/2560, matching the learning speed too. The `raw` store above is kept for this.

### 3. The code change (`experiments/text_encoder/text_store.py`)

One function, `install()`, called at the top of every entry script before argument parsing or model building. It:

1. **Adds one model option** `--text_store DIR` (default empty = stock CLIP behaviour), so it is saved in `args.json` and evaluation scripts pick it up from there.
2. **Passes it into the model** by wrapping `utils.model_util.get_model_args`.
3. **Wraps `MDM.__init__`.** When `text_store` is set: the stock constructor runs **unchanged** (CLIP included), so every weight and the random stream are exactly E003's; then CLIP is deleted (its keys are never saved anyway) and `encode_text` becomes a lookup: caption → row → vector, in CLIP's output shape `[1, B, 512]`. The store must have D = 512 (asserted; the full-size options above would add the layer swap).
4. **Guard against silent CLIP evaluation:** the model gets a persistent buffer `text_store_sha` (the store's sha256 as bytes). It is saved in every checkpoint, so a script that loads an E005 checkpoint **without** `install()` fails (MDM's loader asserts there are no unexpected keys), and a script with `install()` checks that the hash matches the store it was given. A buffer takes no part in the forward pass, the optimizer or the random stream.
5. **Strict lookup:** a caption not in the store raises an error naming it. No silent fallback. Visualization scripts may opt into extras.
6. **Integrity:** at model build the store's sha256 is checked against its manifest; the store path and hash are in the run's `args.json` and checkpoints.
7. **Unchanged:** classifier-free guidance (a dropped caption becomes a zero vector, as with CLIP), the null condition at sampling, the add-to-timestep-token policy, everything else in MDM.

**Scripts that call `install()`:** `experiments/baseline/train_instrumented.py`, `experiments/tier0/eval_tier0.py`, `experiments/baseline/val_loss.py`, `experiments/visualize/sample_checkpoints.py`. Without `--text_store` they behave exactly as now, so E003's harness and results are unaffected.

### 4. Checks before the 10 h run (all must pass)

| Check | What it proves | How |
|---|---|---|
| **G1 Same start** | Every weight is identical to E003's start, and the random stream after model building is the same | Follow `train_mdm.main`'s order up to model creation (seed 10 via `fixseed`, build the train data loader, then the model) with the Qwen store installed; compare every tensor with `E003_mdm50_baseline/model000000000.pt` (exact equality, `text_store_sha` excepted); compare `torch.get_rng_state()` after building with a stock build. |
| **G2 Store = live CLIP** | The lookup path returns what MDM computes live | With the CLIP store installed, encode 2,000 random captions via lookup and via MDM's `clip_encode_text`; max abs difference ≤ 1e-3 (fp16 CLIP). |
| **G3 Coverage** | Every caption training and evaluation will ask for exists | Iterate the train, val and test loaders (train, eval and gt modes) once, look up every caption. |
| **G4 Training path** | The new path trains like E003 when fed CLIP | 2,000 steps with the **CLIP store** (the model is then E003's), same args as E003; per-100-step losses track E003's `train_log.jsonl` (first interval equal to 3 significant digits; later small drift allowed because MDM enables non-deterministic cuDNN). Report the curve; ~6 min. |
| **G5 Qwen store sanity** | The stored vectors are the ones the probe tested | Compare `raw` with the probe's cached vectors (max abs diff small: bf16 batch effects only); re-run the probe's triples on `raw` and on `pca512`: 73% ± a few points each. |
| **G6 Guard** | E005 checkpoints cannot be evaluated as CLIP models by mistake | Save a model built with the store; loading it with stock MDM code must raise. |

### 5. The run

- **Name:** `save/E005_qwen4b_text` (Meeting 04 numbering: E005 = text representation).
- **Args:** E003's training args unchanged, plus `--text_store <abs path>/mdm_assets/text_store/qwen3-emb-4b/pca512`, and `--num_steps 200000`. LR is constant in this recipe (`lr_anneal_steps 0`), so 200k steps is exactly E003's first 200k.
- **Launcher:** `experiments/text_encoder/run_e005.sh`, a copy of `run_e003.sh` with these args and a code snapshot at start.
- **Evaluation:** the same `watch.py` schedule (≤ 200k identical to E003's: every 5k to 50k, every 10k to 200k; APG every 50k; held-out loss), raw and EMA weights. Final test evaluation at 200k; for parity, also run E003's test evaluation at 200k (it has none).
- **Expected time:** ≤ 10 h training (the store lookup replaces CLIP's forward pass, so probably a bit faster); comparisons are by steps, not hours.

### 6. Comparison and decision (written down before the run)

**Data:** val split, CFG 2.5 as the primary sampler (decision of 16.11; APG numbers come along from the harness and are reported as secondary until the APG question is settled). EMA weights primary.

**Window:** checkpoints 170k, 180k, 190k, 200k averaged (single checkpoints move ~±10% in FID).

**Metrics:** FID, R@1/R@3, MM-Dist, Diversity, TMR sim, foot sliding (benchmark); the 13 qualitative checks and TMR sim on the 18 prompts with seeds 0–9 at 25k-step checkpoints to 200k (same prompts and seeds as E003's `vis_all`, so the comparison is paired).

**Predictions:**
- Left/right kick check: up clearly (E003 ~40% at 175–225k).
- Counting checks (3 squats, 3 jumps): up (E003 0% and ~27%).
- Sit-then-stand: unchanged (~10%): order is weak for every pooled vector (probe: 10%).
- R@3: up; FID: about equal; Diversity, foot sliding: unchanged.

**Keep Qwen if** (Simon: "obviously better") R@3 or the counting/left-right checks improve beyond their confidence intervals and FID is not worse beyond its CI. If only the checks improve, report it as "better text following at equal realism".

**Caveats to state with the result:** one seed; TMR shares training data with the benchmark evaluator; the probe used hand-written triples; Qwen reads full captions while MDM's CLIP truncates 16% of them at 20 tokens (part of "CLIP as MDM uses it").

### 7. Tracking (check in at any time)

- **One status command:** `experiments/text_encoder/status.sh` prints gate results, training step, speed and ETA, the latest loss next to E003's loss at the same step, the evaluation queue, and E005 vs. E003 at every evaluated step (FID, R@3, MM-Dist, Diversity; EMA and raw). Usable from another device through the session (`! experiments/text_encoder/status.sh`).
- **Side-by-side report:** `experiments/text_encoder/compare.py` writes `experiments/text_encoder/RESULTS.md` (table + overlay plot of E005 and E003 metrics against steps); refreshed by the status command.
- **TensorBoard overlay:** one TensorBoard over both run directories, so every curve shows E003 and E005 together.
- **Vault note** `60 Experiments/E005 - Qwen text encoder.md`: question, design link, predictions, how to check, results when done; linked from the Experiment log.
- tmux sessions `e005-train`, `e005-eval`, `e005-tb`, same restart behaviour as E003.

## Calls made in this design (check while reading)

- No instruction prefix for Qwen (the instruction in the probe named exactly the tested concepts).
- Option C (Hieu, 2026-12-03): Qwen compressed to 512 by PCA on training captions, projected without centring, scaled to CLIP's mean length; full-size Qwen kept as a follow-up.
- Store the raw 2560-D vectors and derive variants from them, so the follow-up needs no re-encoding.
- E003 gets a test evaluation at 200k for parity (the decision itself uses val).
- Primary sampler CFG 2.5 per the 16.11 decision; APG reported as secondary.
- Window 170–200k for the benchmark; 175–200k for the qualitative checks (25k-step checkpoints: 175k and 200k).

## Left to the builder

- Batch size and progress output of the store build; whether `embeddings.npy` is memory-mapped or loaded.
- G4's drift tolerance after the first interval (report the curve; flag anything beyond ~1% mean relative difference over the first 1,000 steps).
- Wiring the store hash into evaluation JSONs.
