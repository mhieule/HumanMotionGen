# E005c: learned text projection instead of PCA (start = PCA)

Status: approved by Hieu 2026-12-10, running. Predictions and decision rule below were written before the run started.

## 0. Question

E005b compresses Qwen3-Embedding-4B's 2560-D features to 512-D with a **fixed** PCA, for both the pooled caption vector (95.8% of the variance kept) and the per-word token features (87.7% kept). **Does a learned projection do clearly better than the fixed PCA?** (Simon, Meeting 05: "same approach with a linear projection instead of PCA".)

## 1. Design (one change against E005b)

```
E005b:  raw 2560 -> L2 -> PCA·scale (fixed)  -> Linear 512->512 -> MDM       (pooled vector and word tokens)
E005c:  raw 2560 -> L2 -> Linear 2560->512   -> Linear 512->512 -> MDM       (same, the first map is trainable)
```

- Both projections (`proj_text`, `proj_tokens`) are `Linear(2560, 512, bias=False)`, **initialised to exactly E005b's PCA map** (`scale · W_pca^T` from the PCA stores' `transform.npz`). At step 0, E005c computes E005b's function. From step 1, the projections are trained like every other weight (same optimizer, learning rate 1e-4, EMA).
- No bias: PCA had none, and with no bias CFG's dropped text stays an exact zero vector.
- Everything else is E005b: the 512→512 layers, token positions and type vector (same starting weights), seed 10, data order, recipe, 200k steps.
- Raw stores (already built): pooled `mdm_assets/text_store/qwen3-emb-4b/raw` (fp32), tokens `…/tokens/raw` (fp16, 4.5 GB, memory-mapped and shared between processes).
- Cost: +2,621,440 parameters (+14.4%). Token lookup +2.3 ms per batch (~1% of a step).
- Code: `experiments/text_proj/text_proj.py` (`--text_proj learned`), hooks in `text_store.py` and `text_tokens.py`.

## 2. Decisions

- **B (Hieu):** start from PCA, not from random. A random start would change the starting point and the text signal strength (~40× weaker) together with the learnability.
- **Both projections** learnable (one idea: "learned instead of PCA"), keep E005b's 512→512 layers (Claude's call: all shared weights stay E005b's).
- **Same learning rate** (Claude's call). Known confound: under Adam, a layer with 5× more inputs changes its output faster per step. Reported, not corrected.
- **Default if not clearly better: PCA** (Hieu): simpler, smaller stores, fewer parameters.
- **New evaluation schedule** (Meeting 06, section 1b; Simon's rule: FID rarely, deterministic checks often).

## 3. Checks before launch (`mdm_assets/text_store/gates.json`, `proj.*`)

| | Check | Result |
|---|---|---|
| P1 | every E005b weight starts identical, global RNG identical after model creation | 112 tensors, RNG identical |
| P2 | step-0 output equals E005b's | max diff 1.4e-5 (E005b's float16 token storage), uncond 0 |
| P3 | gradients reach both projections, both trainable | ✓ |
| P4 | unconditional output ignores the caption; padding-invariant | 1.0e-6 / 2.4e-6 |
| P5 | E005b and E005c checkpoints refuse to load into each other | ✓ both ways |
| P6 | raw stores cover all 55,870 captions, extras and all 30 check prompts | ✓ |
| P7 | 200-step training: first loss identical to E005b; speed | loss diff 0.0; speed measured while the GPU was shared, see status |
| — | E005b's own checks (`test_text_tokens.py`) still pass with the changed code | 6/6 |

## 4. Evaluation schedule (new standard)

| What | When | Cost |
|---|---|---|
| 18 prompts + 12 order prompts × seeds 0–9, joint checks + TMR sim (`experiments/visualize/run_checks.py`) | every 5k | ~55 s each |
| val benchmark (FID, R-precision, MM-Dist, Diversity, TMR, foot sliding), **EMA only**, 1000 × 3 reps; held-out loss | 50k, 100k, 150k, 170k, 180k, 190k, 200k | ~7–10 min each |
| test split, EMA only, 20 reps | 200k | ~45 min |

The checks are paired with E005b: E005b's 40 checkpoints were back-filled with the same job (same noise per prompt set and seed; its 200k samples reproduce the earlier ones exactly).

Diagnostic (free, from checkpoints): how far each projection moves from PCA, ‖W − W₀‖/‖W₀‖, and the share of its weight outside the PCA subspace (does it use what PCA discarded?).

## 5. Predictions (written before the run)

- FID, R@3, TMR, MM-Dist: **about equal** to E005b (|ΔFID| < 0.05, |ΔR@3| < 0.01, |ΔTMR| < 0.01). PCA already keeps 88–96% of the variance.
- Prompt checks and order checks (pooled): about equal (within ±5 points).
- The projections move little: ‖W − W₀‖/‖W₀‖ < 10% at 200k; the weight outside the PCA subspace stays small.
- Foot sliding: unchanged.

## 6. Decision rule (Hieu)

Adopt the learned projection **only if it is clearly better**: E005c better than E005b beyond the 95% CI on FID, R@3 or TMR sim (val, EMA, window 170k–200k), and nothing worse beyond its CI (FID, R@3, TMR, pooled prompt checks, pooled order checks). Otherwise keep PCA.

If the run has not reached 200k by the next meeting (Meeting 06, ~13 h after launch), the comparison so far (checks every 5k, benchmark at 50k/100k/150k) is reported as interim; the decision waits for the window.

## 7. Assumptions

- A1: one seed per run; paired noise sharpens the comparison, it does not replace a second training run.
- A2: same caveats as E005b for TMR (shares training data with the evaluator) and for the order checks (only walk→sit and jump→walk are validated on real motions).
- A3: E005c and E005b are paired in data order and starting weights; noise and dropout draws diverge after step 0 as soon as the weights differ.

## 8. How to check progress

```bash
experiments/text_proj/status.sh                 # sessions, step/ETA, checks vs E005b, benchmark so far
tmux attach -t e005c-train                      # live training (detach: Ctrl-b d)
# TensorBoard, E005b and E005c overlaid: http://localhost:6009
experiments/text_proj/run_e005c.sh              # after a reboot: resumes everything
```
Results: `experiments/text_proj/RESULTS.md` (`compare.py`, runs at any time, interim or final).
