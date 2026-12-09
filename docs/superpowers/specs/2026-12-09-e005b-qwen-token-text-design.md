# E005b: Qwen per-token text features in MDM (instead of one vector only)

Status: **approved, running** (all decisions taken by Hieu on 2026-12-09; see "Decisions" and "Assumptions" at the end) · 2026-12-09

## 0. Can Qwen give a sequence of features? Yes (checked 2026-12-09)

`experiments/text_tokens/inspect_tokens.py` (Qwen3-Embedding-4B, the revision E005 pinned):

- **Output:** `last_hidden_state` is `[B, T, 2560]`, one vector per token, plus all 37 hidden layers if asked. The tokenizer appends `<|endoftext|>`. **The "embedding" E005 used is just the final state at that last token**, so E005's vector is one element of this sequence.
- **Length:** over all 55,870 captions, mean 16.5 tokens, median 14, p90 28, p99 46, max 165 (924k tokens in total). Storing every token costs 4.4 GiB at 2560-D fp16, 0.9 GiB at 512-D. The lab PC has 30 GB RAM, so either size fits in memory.
- **Scale:** per-token norms are even (first token 111, middle 137, last 136), so there is no attention-sink outlier token. A few channels reach |50| against a median |value| of 1.7, so normalise each token before projecting it.
- **Causal attention:** Qwen is a decoder, so **a token only sees the words before it.** The states for "a person kicks with their" are identical (cos 1.00) whether the caption ends in "right leg" or "left leg"; the two captions differ from "right"/"left" on. The early tokens of a caption therefore lack the rest of the sentence. A bidirectional layer on top fixes that (MDM's own self-attention does, see 2).
- **Order lives in the sequence, not in the vector.** "a man sits down, then stands up" vs "a man stands up, then sits down": last-token cos **0.95** (almost the same vector, which is why every pooled encoder failed the order triples), while per position the states differ clearly (cos 0.57–0.81 from "sits"/"stands" on). The sequence keeps *which action comes first*; the pooled vector mostly loses it.

So per-token conditioning is possible with the store we already have the model for. It targets exactly the failure E005 could not fix: **order** (sit-then-stand 10% → 15%, within noise; 3 jumps then turn 25% → 30%).

## Intent

Find out whether giving MDM the **whole token sequence** of the caption, not only Qwen's pooled vector, fixes the sequence/order failures and improves left/right and counting further, without losing E005's FID and R@3 gains.

## Goals, non-goals, anti-goals

- **Goals:** one 200k-step run (E005b) that is E005 **plus** the token sequence, and nothing else; a versioned per-token store; a larger set of order checks so the answer is not decided by 20 samples of one prompt; a comparison with E005 judged against predictions written beforehand.
- **Non-goals:** a new backbone (DiT, adaLN, MMDiT: a later Tier 1 architecture run); a different text model; tuning which Qwen layer to use (last layer only, see open decision D3).
- **Anti-goals:** removing E005's pooled vector (then the run would change two things: adding tokens *and* removing the vector); a frame position encoding that depends on caption length; a CFG "no text" that still leaks text through the tokens.

## Approaches

**A. Text tokens inside MDM's existing encoder (recommended).** The sequence the transformer sees goes from `[cond, frame 1 … frame 196]` to `[cond, text 1 … text T, frame 1 … frame 196]`. `cond` is E005's token (timestep + pooled Qwen vector), unchanged. Every layer's self-attention can now read individual words, and the text tokens attend to each other in both directions, which also repairs Qwen's causal blind spot.
- Same 8 layers, same widths. New parameters: one token projection (512 → 512, 0.26M) and a small text position/type embedding (33k); about +1.5% on top of E005's ~18M.
- Compute: +17 tokens on average on 197, about +10–15% per step (attention is a small part of MDM's cost).
- Same idea as recent image models that put text tokens and image tokens in one attention (in-context conditioning, the simplest form of MMDiT's joint attention), with MDM's layers.

**B. MDM's built-in cross-attention decoder (`--arch trans_dec`, the `bert` path).** Already in MDM, with a released checkpoint (`humanml_trans_dec_512_bert-50steps`, DistilBERT tokens). It changes the backbone from encoder to decoder (each layer gains a cross-attention block, roughly +1/3 parameters) **and** the text form, i.e. two changes against E005. Its released checkpoint is still useful as a free data point (pre-check P2).

**C. DiT/MMDiT block with adaLN-Zero + joint or cross attention.** The modern target, but a backbone rewrite. It belongs to the Tier 1 architecture run, and it will reuse what this run teaches about the token store and the order checks.

A is the smallest change that answers the question, keeps E005 as the paired reference, and has no unpaired architecture difference.

## Design (approach A)

### 1. Per-token store (built once)

`experiments/text_encoder/build_store.py qwen-tokens` writes `mdm_assets/text_store/qwen3-emb-4b/tokens/`:
- `raw/`: `tokens.npy` `[924k, 2560]` float16 (4.4 GiB) and `offsets.npy` `[N + 1]`. Caption *i* owns rows `offsets[i]:offsets[i+1]`, in the same row order and `captions.json` as every other store. Kept as the source for later variants (other widths, a learned projection).
- `pca512/` (**the E005b input**, D4): E005's recipe, refitted on tokens. L2-normalise every token; PCA on **all tokens of the training captions** (final token included), mean-centred for the fit; keep 512 directions; project **without centring**; scale so the mean token norm on train equals CLIP's mean norm (as E005). Float16, 0.9 GiB, loaded into RAM. `transform.npz` stored next to it.
- **Why refit and not reuse E005's `W`** (measured, `experiments/text_tokens/pca_fit_tokens.py`, 3000 train captions, 47k word tokens): E005's `W` keeps 95.8% of the final token's variance but only **50%** of the other tokens' (61% of their energy); the mean word token and the mean final token point in different directions (cos 0.68). A PCA fitted on the tokens keeps **87%** of held-out word-token variance (75% of the final token's).
- Exactly E005's encoding (revision, bf16, no instruction, last hidden layer), but **no left padding**: each caption is encoded so its token states are bit-identical to what it gets alone. A check: the last row of every caption equals E005's `raw` vector (up to bf16 rounding).
- `manifest.json` as for the other stores (sha256, versions, token count, truncation stats). Extras for visualization prompts go in the same append-only way.

### 2. Model change (extension module, same pattern as `text_store.py`)

New option `--text_tokens DIR`, only valid together with `--text_store` (E005's pooled store). It is off by default; without it the code is E005 byte for byte.
1. **Token input:** for each caption, look up its T token vectors from `pca512/` (cap T at 64, the last 64 kept if longer, so `<|endoftext|>` is always present; truncates < 0.5% of captions, logged). They are already normalised and on CLIP's scale (store step), so they go straight into a new `Linear(512 → 512)`, the same shape as E005's text layer.
2. **Positions:** frames keep MDM's sinusoidal encoding **with exactly the indices they have in E005** (position 0 = cond token, 1… = frames). Text tokens get their own learned position embedding (64 × 512) plus a learned "text" type vector, added after the projection. A frame's position no longer depends on how long its caption is.
3. **Padding:** captions in a batch differ in length. Padded text slots are masked as attention keys (`src_key_padding_mask`); frames stay unmasked as in E003/E005 (`mask_frames` off).
4. **Output:** only the frame outputs are read, exactly as now.
5. **Classifier-free guidance:** one coin per sample, `cond_mask_prob` 0.1 as in E005. When it drops the text, it zeroes the pooled vector (as E005 does) **and masks all text tokens**, so "no text" really carries no text. The same at sampling time for the unconditional branch.
6. **Initialisation:** all weights shared with E005 are created first, from the same seed, so they start identical to E005's. The new layers are created afterwards from a separate fixed generator, so adding them doesn't shift any other random stream (data order, noise, dropout).

### 3. Checks before the 10 h run (all must pass)

- G1: `--text_tokens` off → the training step is bit-identical to E005's (as E005's G-check did against stock MDM).
- G2: on, at step 0, every weight shared with E005 equals E005's initial weights, and the global RNG after model creation is identical, so the data order is E005's. (The diffusion noise and dropout masks are only paired at step 0: the longer sequence uses more GPU random numbers per step. See assumption A6.)
- G3: in `tokens/raw`, the last token per caption matches `qwen3-emb-4b/raw` (cos > 0.999) for every caption; `tokens/pca512` reproduces from `raw` + `transform.npz`; every training/val/test caption and every check prompt is present.
- G4: CFG null: with `uncond`, the output doesn't change when the caption changes (fixed noise).
- G5: a batch with two copies of a caption padded to different lengths gives the same output.
- G6: speed: steps/s on the lab PC vs E005 (expected −10–15%), and peak memory.
- G7: a checkpoint trained with tokens refuses to load without the token store, and vice versa (as `text_store_sha` already does).

### 4. More order checks (needed, or the answer is noise)

The current set has 2 order prompts (sit-then-stand, 3 jumps then turn): 20 samples per checkpoint pair, CI about ±25 points. Added (2026-12-09, before any E005b result): **6 pairs, each written in both orders** (12 prompts, `experiments/text_tokens/order_prompts.json`), each with a check on *which event comes first* (`experiments/text_tokens/order_checks.py`):

| Pair | Prompts | Check |
|---|---|---|
| walk / sit | "a person walks forward, then sits down." · "a person sits down, then stands up and walks forward." | centre of the walking frames vs centre of the sitting frames |
| jump / walk | "… jumps up and down in place, then walks forward." · "… walks forward, then jumps up and down in place." | jump peaks vs walking centre |
| walk / run | "… walks forward, then starts running." · "… runs forward, then slows down to a walk." | 2nd half of the movement ≥ 1.3× faster than the 1st (or the reverse) |
| left / right arm | "… raises their left arm above their head, then … right arm …" and the reverse | which wrist first rises above its shoulder |
| wave / walk | "… waves with their right hand, then walks forward." and the reverse | right hand at shoulder height vs walking centre |
| turn left / right | "a person turns left, then turns right." and the reverse | sign of the first two ≥ 45° turns of the body's facing |

- **Length:** every order prompt is sampled at 9.8 s (196 frames, the maximum), so two actions fit (the clip-length question from Meeting 05 is still open for the 18 old prompts).
- **Sampling:** E003, E005 and E005b at 175k + 200k, seeds 0–9, same noise in all three runs (after_run.sh). 240 samples per run.
- **Calibration** (`order_checks_calibration.md`, HumanML3D motions whose whole-clip caption states the order, one "then" only): walk→sit passes 95% of its motions (0% of the reverse), jump→walk 86% (5%). The other checks have too few such motions (0–10) or low pass rates (walk→run 24%) to be calibrated: **they are reported, but the decision uses the pooled rate over all 12 and, separately, the two calibrated pairs.** The checks run on saved joint positions, so they can be improved later without resampling (any change must be made without looking at E005b vs E005, and is logged).
- A model that ignores order can at best pass about half of each pair; one that reads order passes both directions. This also answers Simon's request to expand the checks.

### 5. Pre-checks without training: **skipped** (D5, Hieu 2026-12-09). Kept here for reference only

- **P1, token probe (≈ 30 min):** the E005 probe once more, with a small attention-pooling head (one learned query attending to the tokens) in place of the ridge map. Does the sequence predict TMR's motion embedding better than the last token alone (R@1 0.718), and does it pass more order triples after the map? Caveat: TMR's motion embedding itself only passes 50% of order triples, so this can show a gain but can't rule one out.
- **P2, MDM's released token model (≈ 1 h, no training):** download `humanml_trans_dec_512_bert-50steps` and run our benchmark plus all checks, paired with the released `humanml-encoder-512-50steps` (CLIP vector). Same authors, same recipe and length, only the backbone and text form differ. If DistilBERT tokens already lift sit-then-stand clearly, that is strong evidence for E005b; if not, it lowers the expectation (but DistilBERT is far weaker than Qwen-4B).

### 6. Run and comparison

- E005's recipe exactly (trans_enc, 8 × 512, batch 64, lr 1e-4, 200k steps, seed 10, EMA, DDPM 50, CFG 2.5), plus `--text_tokens`.
- **Reference: E005 at the same steps.** E003 stays as the CLIP reference.
- Same evaluation queue as E005: val every 10k (FID, R@1/3, MM-Dist, Diversity, TMR sim, foot slide; EMA and raw), the 170–200k window with CIs, test split at 200k, prompt checks at 175k + 200k (seeds 0–9, same noise in both runs).
- Report steps/s and wall-clock too: if the run is 15% slower per step, compare at equal time as well.

### 7. Predictions (fixed 2026-12-09, before launch)

- Order checks (the 12 new prompts), pooled: **up clearly** vs E005 (beyond the CI); E005b ≥ 60% pooled. (A model that ignores order can't exceed ~50% on a pair; the checks miss some correct motions, so a perfect model scores below 100%.)
- Sit-then-stand (old prompt): up from 15% (E005).
- Right-leg kick: up (65% → ≥ 80%): the word "right" is a token of its own now.
- R@3 / MM-Dist / TMR sim: ≈ E005 or slightly better.
- FID: ≈ E005 (no strong reason either way).
- Counting (3 squats): unchanged unless the clip-length check says the prompt is feasible.
- Early training: possibly slower again (new layers start random), as E005 was until 20k.

**Decision rule:** keep the token path if the pooled order checks improve beyond their 95% CI **and** neither FID nor R@3 is worse than E005 beyond its CI. If only the checks improve and FID is worse, report it and discuss before adopting.

### 8. Cost (actual)

Store build 2 min GPU encoding + ~5 min PCA. Implementation, G-checks and order checks: one evening. Run: E005 took 14.1 h for 200k steps with evaluation sharing the GPU, then ~3 h of evaluation and after-run sampling; E005b ≈ 15–16 h training + ~3–4 h after (the order prompts add sampling for three runs).

## Decisions (all by Hieu, 2026-12-09)

- **D1. Approach A:** tokens inside the existing encoder.
- **D2. Keep E005's pooled vector as the cond token** (proposal accepted): E005b = E005 + tokens, one change. "Tokens only" is a later remove-one ablation, once tokens are shown to help.
- **D3. Last Qwen layer** (proposal accepted): the only layer Qwen was trained to make useful as output, and its final token is exactly E005's vector. A middle layer (or a mix) is a separate later run, chosen with a per-layer probe.
- **D4. PCA-512 as in E005**, refitted on all train tokens (E005's own PCA keeps only 50% of the word tokens' variance; the refit keeps 87.7%). The 2560-D raw tokens are stored for later variants.
- **D5. No P1/P2 pre-checks.** The G-checks and the order checks remain.

## Assumptions (made while implementing, 2026-12-09)

- **A1. Token cap 64** per caption, keeping the last 64 (so `<|endoftext|>` is always in); affects 0.14% of captions.
- **A2. New layers:** `Linear(512 → 512)` for the tokens, a learned position table (64 × 512, init N(0, 0.02²)) and a learned "text" type vector (same init); 296k parameters (+1.7%). Frames keep E005's sinusoidal positions 1…F (cond = 0).
- **A3. Padding** of shorter captions is masked as attention keys; frames stay unmasked as in E003/E005 (`mask_frames` off).
- **A4. CFG:** one coin per sample (cond_mask_prob 0.1, as E005). The coin is read from MDM's own `mask_cond` output (a zeroed pooled vector), so no extra random number is drawn; dropped samples get every text token masked. At sampling time the unconditional branch masks all tokens too.
- **A5. Store:** tokens encoded one caption per row with right padding (causal attention: the real tokens never see the padding), last layer, bf16 compute, stored float16. PCA fitted on the 739k tokens of the training captions (centred), projected uncentred, scaled so the mean train token norm equals CLIP's mean norm (10.16), as E005.
- **A6. Pairing with E005:** identical starting weights for every shared layer and identical data order (G2). The diffusion noise and dropout are paired only at step 0, because the longer sequence consumes more GPU random numbers per step. So E005b vs E005 is less tightly paired than E005 vs E003 was.
- **A7. Order checks:** 6 pairs × 2 orders, sampled at 9.8 s; only walk/sit and jump/walk are calibrated on real motions (section 4). Decision on the pooled rate and, separately, on the calibrated pairs.
- **A8. Evaluation** exactly as E005 (val every 10k with EMA + raw, window 170–200k, test at 200k, APG at 200k, the 18 prompts at 25k…200k with seeds 0–9), plus the order prompts for E003, E005 and E005b at 175k + 200k.

## How to check progress

- `experiments/text_tokens/status.sh`: sessions alive, step, steps/s, ETA, loss vs E005, evaluation queue, latest metrics of E003 / E005 / E005b.
- `tmux attach -t e005b-train` (or `e005b-eval`); TensorBoard with all three runs: http://localhost:6008.
- When finished: `mdm_assets/save/E005b_qwen4b_tokens/DONE` exists and `experiments/text_tokens/RESULTS.md` has the full comparison.
