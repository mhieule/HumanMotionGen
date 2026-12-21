# E005d: word tokens through cross-attention instead of the encoder sequence

Status: requested by Hieu 2026-12-13 ("run exp 005d"); design calls below are Claude's, launched the same day. Predictions and decision rule were written before the run started.

## 0. Question

The LingBot papers feed text tokens into a model in only two ways ([notes from 2026-12-13](#9-lingbot-background)):

- **in the sequence, shared weights** (LingBot-Video, Qwen3-VL-4B tokens): E005b already does this.
- **cross-attention in every block** (LingBot-VA 1/2, LingBot-World 1/2, all Wan-based): not tried yet.

**Do the Qwen word tokens work clearly better as fixed context that the frames read through cross-attention than as tokens inside the encoder sequence?** This is the last text-side experiment.

## 1. Design (one change against E005b)

```
E005b:  [cond | text_1..text_T | frame_1..frame_F] -> 8 x (SelfAttn -> FFN)
E005d:  [cond | frame_1..frame_F]                  -> 8 x (SelfAttn -> CrossAttn(text_1..text_T) -> FFN)
```

- The sequence goes back to stock MDM: cond token (timestep + pooled PCA-512 vector) plus frames, with E005's sinusoidal positions.
- The word tokens are built exactly as in E005b: PCA-512 store → `embed_text_tokens` + learned `text_pos` + `text_type`, with the same layers and starting weights. They become the keys/values of a new cross-attention block in each of the 8 layers.
- New block (`CrossAttnBlock`): `nn.MultiheadAttention(512, 4 heads, dropout 0.1)`, residual, LayerNorm, post-norm. It is the middle block of `nn.TransformerDecoderLayer`. The block order is that of LingBot-World/Wan: self-attention → text cross-attention → FFN. The cond token cross-attends too.
- The text tokens are context only: they are not updated from layer to layer, and frames do not write to them. In E005b both happen.
- Padding is masked as keys. CFG: dropped samples get all text keys masked and the cross-attention output multiplied by 0, so the unconditional model never sees the caption. At init, the unconditional output equals E005b's (X2).
- Everything else is E005b: PCA-512 stores, seed 10, data order, all 112 E005b tensors with the same starting values, recipe, and 200k steps.
- Cost: **+8,413,184 parameters (+46%)**, −3% steps/s, about the same GPU memory (the sequence is up to 64 tokens shorter).
- Code: `experiments/text_xattn/text_xattn.py` (`--text_xattn`), hooked in through `text_store.py`.

## 2. Decisions (Claude's calls, open to correction)

- **Starting point: E005b with PCA**, not E005c: E005c's decision was "keep PCA".
- **The pooled vector stays in cond**, as in E005b (D2). Only the word tokens move, so this is one change.
- **Parameter count not matched** (+46%). Matching would need a narrower model or fewer layers, a second change. Reported as a confound. In LingBot, cross-attention also comes with its own weights.
- **New blocks use default PyTorch init** (not zero-init): trained from scratch together with everything else. The fresh LayerNorm makes the unconditional path start at E005b's.
- **Fixed seed 5006** for the new blocks, global RNG saved and restored: E005b's weights and data order are unchanged.
- **Default if not clearly better: keep E005b** (Hieu's rule from E005c, applied again).

## 3. Checks before launch (`mdm_assets/text_store/gates.json`, `xattn.*`)

| | Check | Result |
|---|---|---|
| X0 | hand-written layer loop (no cross-attention) = `nn.TransformerEncoder`, eval and train | diff 0.0 |
| X1 | every E005b weight starts identical, global RNG identical after model creation | 112 tensors, RNG identical; +8,413,184 params |
| X2 | unconditional output ignores the caption and equals E005b's unconditional output at init | 0.0 / 1.5e-6 |
| X3 | padding-invariant; kept and dropped samples in one batch are independent | 2.5e-6 / 2.5e-6 |
| X4 | gradients reach all 8 blocks and the token layers; swapping only the word tokens changes the output | ✓ (mean abs change 0.063) |
| X5 | E005b and E005d checkpoints refuse to load into each other | ✓ both ways |
| X6 | `--text_xattn` off: forward is E005b's, bit-identical | ✓ |
| X7 | 200-step training: losses track E005b; speed | 0.4928 vs 0.4935 at step 200; 5.34 vs 5.50 steps/s; 6.53 vs 6.58 GB |
| — | E005b's and E005c's own checks with the changed install chain | 6/6, 6/6 |
| — | prompt-check job loads an E005d checkpoint (`run_checks.py`, 200-step test run) | ✓ |

## 4. Evaluation (lean schedule, same as E005c)

| What | When |
|---|---|
| 18 prompts + 12 order prompts × seeds 0–9, joint checks + TMR sim | every 5k (paired with E005b's back-filled checks) |
| val benchmark, EMA only, 1000 × 3 reps; held-out loss | 50k, 100k, 150k, 170k, 180k, 190k, 200k |
| test split, EMA only, 20 reps | 200k |

## 5. Predictions (written before the run)

- FID, R@3, TMR, MM-Dist: **about equal** to E005b (|ΔFID| < 0.05, |ΔR@3| < 0.01, |ΔTMR| < 0.01). Nothing in LingBot predicts a direction, and both designs see the same token features.
- Order checks: if anything, slightly **better** (frames read the word order directly from fixed text tokens with their positions, rather than through tokens that are also mixed by self-attention). Low confidence; expected within ±5 points.
- Prompt checks: about equal (±5 points). Foot sliding: unchanged.
- Training loss: slightly lower than E005b's (more parameters), which does not by itself mean better samples.

## 6. Decision rule

Adopt cross-attention **only if it is clearly better**: E005d better than E005b beyond the 95% CI on FID, R@3 or TMR sim (val, EMA, window 170k–200k), and nothing worse beyond its CI (FID, R@3, TMR, pooled prompt checks, pooled order checks). Otherwise keep E005b, and the text side closes with E005b as the text setup.

## 7. Assumptions and caveats

- One seed per run. Paired noise sharpens the comparison; it does not replace a second training run.
- +46% parameters: a win could come from capacity rather than from where the text enters. A tie or loss does not have this problem.
- Same TMR and order-check caveats as E005b/E005c (TMR shares training data with the evaluator; only walk→sit and jump→walk are validated on real motions).

## 8. How to check progress

```bash
experiments/text_xattn/status.sh                # sessions, step/ETA, checks vs E005b, benchmark so far
tmux attach -t e005d-train                      # live training (detach: Ctrl-b d)
# TensorBoard, E005b and E005d overlaid: http://localhost:6010
experiments/text_xattn/run_e005d.sh             # after a reboot: resumes everything
```
Results: `experiments/text_xattn/RESULTS.md` (`compare.py`, runs at any time, interim or final).

## 9. LingBot background

| Paper | How text enters |
|---|---|
| LingBot-VA (2601.21998) | frozen T5, cross-attention; MoT is used for video + action only |
| LingBot-World (2601.20540) | cross-attention; actions via Plücker → AdaLN |
| LingBot-World 2.0 (2607.07534) | cross-attention with chunk-wise prompts and a causal cross-attention mask |
| LingBot-VA 2.0 (2607.08639) | cross-attention to a frozen language model |
| LingBot-Video (2607.07675) | Qwen3-VL-4B tokens concatenated into a single shared stream (= E005b's design) |
