# E006: noise scale s = 5 on 263-D (design)

Date: 2026-12-16. Background and ranking: `vault/60 Experiments/Research - Motion representation.md`.

## 1. Question and why
Our normalised 263-D features are rank-deficient and strongly anisotropic. On 1,500 train clips, 117 of 263 directions carry < 10⁻³ of the top variance, and the condition number is 1.4·10⁶. Under MDM's schedule the small directions only resolve at the very end of sampling.

MotionSpaceFlow (2609.34190) fixes this with a larger source-noise scale: FID 0.111 → 0.046 on 263-D and 0.144 → 0.038 on XYZ (67-D evaluator, flow matching, x-prediction). SD3's resolution shift is the same idea in images.

E006 asks whether the noise level alone helps MDM on the representation we already have. It is also the prerequisite for E007 (XYZ), which is expected to fail without it (LNMM: MDM on raw joints gets FID 1.557).

## 2. Approach
**One change against E005d.** The flag is `--noise_scale 5` (`experiments/noise_scale/noise_scale.py`, installed through `text_store.install()`).
- **Training.** `x0' = x0 / 5`, `x_t = sqrt(ᾱ_t) x0' + sqrt(1−ᾱ_t) ε`. The model predicts x0' (MDM's target, unchanged). The loss is `25 · MSE(x̂0', x0')` = the data-space x₀ MSE. This keeps the per-timestep loss weighting and the logged loss in data units.
- **Sampling.** The unchanged 50-step DDPM loop runs from N(0, I). The result is multiplied by 5.
- **Equivalence.** Every timestep's SNR is divided by 25 (log-SNR −3.22). In data units the noise is 5× larger. Nothing else changes: weights, init, RNG streams, data order, text path (Qwen PCA-512 + cross-attention), CFG 2.5, EMA, seed 10, 200k steps.

**Alternatives considered:**
- Changing the beta schedule. Equivalent in principle, but less transparent.
- Switching to flow matching first. A larger change; the evidence for 263-D is conflicting.
- Scaling `Std` in the data loader. It touches every loader and renderer: eval, checks, val loss and the visualisation scripts all read `Mean`/`Std`.

Wrapping the diffusion object keeps every caller unchanged.

**Consequence of the discrete schedule (accepted, reported).**
- MDM's cleanest step (t = 0) has SNR 571. With s = 5 it becomes 22.9, i.e. noise std 0.21 of the data instead of 0.04, so the final x₀ prediction is made from a noisier input.
- The noisiest half of the steps (t ≥ 25) now have SNR < 0.035.

Flow matching reaches SNR → ∞ at the data end; ours does not. If s = 5 hurts through this, s = 2.5 is the follow-up.

## 3. Pre-launch checks (all passed 2026-12-16, `mdm_assets/text_store/gates.json`, `noise.*`)

| ID | Check | Result |
|---|---|---|
| N0 | Off is unchanged: no option or s = 1 gives identical weights, RNG, no buffer, stock methods | pass |
| N1 | s = 5 shares every weight and the RNG state with s = 1; adds buffer `noise_scale` | pass |
| N2 | Network input = `sqrt(ᾱ) x0/5 + sqrt(1−ᾱ) ε`; loss = `25 · MSE(pred, x0/5)` exactly | pass |
| N3 | s = 5 sampling = 5 × the stock loop (bit-identical); `dump_steps` scaled; `clip_denoised=True` refused | pass |
| N4 | MDM's geometric losses refused with s ≠ 1 | pass |
| N5 | Checkpoints don't mix (s = 5 ↔ 1, 3 → 5 refused; 5 → 5 loads) | pass |
| N6 | Every sampler call in the eval path passes `clip_denoised=False` | pass |
| N7 | 200 steps: s = 1 reproduces E005d's losses exactly; s = 5 trains, 5.32 vs 5.33 steps/s | pass |

## 4. New metrics (from E006 on, back-filled for E005d where possible)
- **Bone-length error** (`bone_cm`): mean |bone length − HumanML3D bone length| over bones and frames, in cm. Real motion gives 0 (every clip is retargeted to one skeleton; measured spread < 10⁻⁶ m).
  - Added to `scripts/motion_stats.stats`, so it appears in the benchmark JSONs (`PHYS_KEYS`), the check samples' `scores.json` and TensorBoard (`Physics/bone_cm`).
- **Physics in the 5k checks:** jerk, foot slide, floating and bone error, pooled over the 300 check samples (`checks/s*.json → physics`, TensorBoard `Checks/*`).
  - Jerk was already computed per sample but never aggregated.
  - For E005d, `compare.py` recomputes the same numbers from the stored check samples, with bone error from the float16 joints for both runs.

## 5. Evaluation, predictions, decision rule
Lean schedule as E005d: checks every 5k; val benchmark at 50k/100k/150k and 170k–200k; test at 200k. The report is `experiments/noise_scale/RESULTS.md`, produced by `compare.py`.

Predictions (written before the run; val window 170k–200k vs E005d):
- FID lower by ≥ 10% (E005d 0.309 → ≤ 0.28).
- R@3 and TMR about equal or better.
- Jerk not worse (higher noise should not add jitter with x₀ prediction).
- Foot sliding about equal.
- The training loss is higher by design (25× lower SNR), not a sign of trouble.

**Decision rule:** adopt s = 5 only if FID, R@3 or TMR is clearly better beyond the CI, and nothing is worse beyond its CI. "Nothing worse" includes the pooled prompt/order checks and jerk, both window and checks.

## 6. Runs alongside (no training)
**E006-0 conversion check** (`experiments/noise_scale/roundtrip_check.py`):
- Real test motions go 263-D → joints (`recover_from_ric`) → 263-D (HumanML3D's `process_file` IK) → evaluator.
- It reports FID, R-precision and the feature error, plus jerk and bone error of real motions.
- It sets the floor for judging E007 (XYZ) on the 263-D evaluator.
