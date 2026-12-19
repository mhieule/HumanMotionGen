# E007: absolute XYZ joint positions + noise scale s = 5 (design)

Date: 2026-12-19. Background and ranking: `vault/60 Experiments/Research - Motion representation.md` (§4 option 2, §5).
Prerequisites: E006 (`docs/superpowers/specs/2026-12-16-e006-noise-scale-design.md`) and its conversion check
E006-0 (`experiments/noise_scale/ROUNDTRIP.md`).

## 1. Question and why
Is the 263-D HumanML3D feature vector holding MDM back? 263-D is redundant (positions, 6D rotations and velocities all
encode the same joints), rank-deficient (117/263 directions below 10⁻³ of the top variance) and stores the root as
velocities that must be integrated. Absolute joint positions (22 × 3 = 66 values per frame) have none of these
properties. Controlled comparisons favour them *with the right recipe*: MotionSpaceFlow XYZ 0.038 vs 263-D 0.046
(x-prediction, s = 5, bidirectional); LNMM 0.087 vs 0.272. Without extra noise XYZ is expected to fail (LNMM:
MDM on raw joints, FID 1.557), because root translation dominates the variance (2 PCs hold 90% in global XYZ).

**Decided with Hieu (2026-12-19):** one run, XYZ at s = 5 (option A). A control at s = 1 is not run; the papers
already support the noise claim. E006 rejected s = 5 *on 263-D* (R@3 −0.018 and foot sliding +1 cm/s); for XYZ the
noise scale is treated as part of the representation's recipe, not as a separate change.

Two comparisons, two purposes:
- **E007 vs E006** (both s = 5, same text path): the representation effect alone. This is the scientific answer.
- **E007 vs E005d** (current default): whether XYZ + s = 5 replaces the default.

Numbering: the old "E007 learning rate" in `Plan - Tier 1-2 experiments.md` predates the E005 series; the research
note's sequence replaces it (renumber that plan when this design is committed).

## 2. Approaches considered
Every downstream script (5k checks, FID benchmark, held-out loss, videos, `compare.py`) consumes model output as
normalised 263-D features. The choice is where XYZ ↔ 263-D conversion happens.

1. **Convert at the diffusion boundary (chosen by Hieu).** A `--motion_rep xyz` option, installed through
   `text_store.install()` like `--noise_scale`. The data loader still serves 263-D; training converts it to
   normalised XYZ on the GPU; sampling converts the XYZ output back to normalised 263-D with HumanML3D's IK, so
   every caller stays unchanged.
2. Native XYZ pipeline (XYZ data, XYZ samples, an XYZ branch in ~8 eval/check/render scripts). Cleaner in
   principle, but many branches that can drift from the 263-D path we compare against.
3. Convert only at the evaluator input. Checks and videos still need XYZ branches; costs about as much as 2 and
   saves less than 1.

## 3. Design

### 3.1 Representation
- **Features:** global joint positions from `recover_from_ric(denormalised 263-D, 22)`, shape [T, 22, 3] → [T, 66]
  (joint-major, x y z per joint). Deriving them from 263-D (not from `new_joints/`) keeps frames, crops and the
  canonical orientation identical to the 263-D data, so the E006-0 conversion floor (FID 0.0004) applies exactly.
- **Normalisation ("shared-axis"):** per-feature mean (66 values); one std per axis (x, y, z), pooled over joints and
  frames. Keeps the skeleton's geometry undistorted within each axis (per-feature std would stretch small-variance
  joints). Statistics from the **train split**, computed once over the derived XYZ, stored in
  `mdm_assets/xyz/{Mean,Std}.npy` with a `manifest.json` (split, clip count, date, code commit).
- **Model:** MDM unchanged except input/output width: `njoints = 66, nfeats = 1` (instead of 263). The input/output
  linear layers shrink; everything else (8 × 512 transformer, Qwen PCA-512 vector + tokens via cross-attention,
  x₀ prediction, 50-step DDPM, CFG 2.5, EMA) is E006/E005d.

### 3.2 Training path
`training_losses(model, x_start_263, t, …)`:
1. denormalise 263-D with MDM's Mean/Std → `recover_from_ric` (torch, batched, on GPU) → [B, T, 66];
2. normalise with the XYZ Mean/Std → reshape to MDM's layout [B, 66, 1, T];
3. hand to the (noise-scaled) stock loss. Padded frames beyond each length are garbage after conversion; MDM's loss
   mask already ignores them (verify, check X4).

**Composition with `--noise_scale`:** the XYZ wrapper is the *outer* wrapper. Training: 263-D → XYZ → ÷ s → stock.
Sampling: stock loop → × s → XYZ → IK → 263-D.

### 3.3 Sampling path
`p_sample_loop` / `ddim_sample_loop` wrapped: the stock loop (via the noise-scale wrapper) returns normalised XYZ
[B, 66, 1, T]. For each sample, the valid frames (`model_kwargs['y']['lengths']`) are denormalised and passed through
`process_file(joints, 0.002)` (uniform skeleton → floor → face Z+ → IK → velocities, foot contacts), the last frame
repeated (process_file returns one frame fewer), normalised with MDM's 263-D Mean/Std, zero-padded to T. Output
shape [B, 263, 1, T], exactly what callers expect.
- IK runs on CPU; measured 26 ms per clip (mean length 151) single-threaded. Run it in a process pool (8 cores):
  ~15 s per 3,000 benchmark samples, ~1 s per 300 check samples.
- `dump_steps` / intermediate outputs: convert each dumped step the same way (or refuse; builder's call, but must
  not silently return XYZ).

### 3.4 What `process_file` hides, and the raw-XYZ metrics
`process_file` retargets every motion onto the standard skeleton before IK. That **forces correct bone lengths** and
re-places the motion on the floor, facing Z+. Consequences:
- The 263-D evaluator (FID, R-precision, MM-Dist, Diversity) and TMR score the cleaned motion. This is the only way
  to compare with E003–E006 and is reported as such, next to the 0.0004 conversion floor.
- **Physics metrics must also be measured on the raw XYZ output**, before IK: bone-length error, jerk, foot slide,
  floating. The sampler wrapper keeps the raw denormalised joints of the last call (e.g. `diffusion.last_raw_xyz`,
  list of [len, 22, 3]); the benchmark and `run_checks.py` compute `motion_stats.stats` on them when present and log
  them under a `raw_` prefix (`Physics/raw_bone_cm`, `Checks/raw_jerk`, …). 263-D runs are unaffected.
- RESULTS.md reports both: "after IK" (comparable with E005d/E006) and "raw" (what the model actually makes).

### 3.5 Safety and guards (as in E006)
- No `--motion_rep` / `--motion_rep hml` = stock path, byte for byte.
- The model carries a buffer `motion_rep` (saved in checkpoints); XYZ checkpoints refuse to load into 263-D models
  and vice versa.
- MDM's geometric losses and `clip_denoised=True` refused with `xyz`.
- Editing / inpainting entry points refused.

### 3.6 Files
`experiments/xyz_rep/`: `motion_rep.py` (option, wrappers, conversion), `build_stats.py` (XYZ Mean/Std),
`test_motion_rep.py` (checks X0–X7), `check_speed.sh`, `run_e007.sh`, `status.sh`, `after_run.sh`, `compare.py`
(three-way E005d / E006 / E007). Small edits: `text_store.install()` (install the option after `--noise_scale`),
`run_checks.py` and the benchmark (raw-XYZ physics when present). The launcher snapshots code as E006 does.

## 4. Pre-launch checks (all must pass; recorded in `mdm_assets/text_store/gates.json` under `xyz.*`)

| ID | Check |
|---|---|
| X0 | Off is unchanged: without the option, model, weights, RNG and losses identical to E006's config |
| X1 | GPU batched 263-D → XYZ equals per-clip numpy `recover_from_ric` (max error < 1e-5 m) |
| X2 | XYZ normalise → denormalise is exact; stats match a recomputation on a random 10% of train clips (< 1%) |
| X3 | Sampler output path on *real* test motions (XYZ in, 263-D out) reproduces the E006-0 floor: FID ≈ 0.0004, R@3 0.799 |
| X4 | Lengths: IK only on valid frames, padding zeros, shape [B, 263, 1, T]; training loss ignores padded frames |
| X5 | Composition with `--noise_scale 5`: network input = `sqrt(ᾱ) xyz/5 + sqrt(1−ᾱ) ε`; sampling = 5 × stock loop, then IK |
| X6 | Checkpoint guards (xyz ↔ hml refused; s mismatch still refused) and geometric-loss / clip refusals |
| X7 | 200-step smoke run trains; steps/s within 10% of E006 (5.3); one benchmark pass and one check pass run end to end, raw metrics logged |

## 5. Run, evaluation, predictions, decision rule
- **Run:** `save/E007_xyz_s5`, seed 10, 200k steps, `--text_store … --text_tokens … --text_xattn --noise_scale 5
  --motion_rep xyz`. Same seed and data order as E006; initial weights are *not* identical (input/output layers
  differ in size, which shifts the RNG stream), reported.
- **Lean eval schedule** as E006: checks (18 + 12 order prompts × seeds 0–9) every 5k; val benchmark at 50k/100k/150k
  and the 170k–200k window (EMA, CFG 2.5); test at 200k (20 reps). TensorBoard overlays E006 and E005d.
- The training and held-out losses are in normalised XYZ units: not comparable with E005d/E006.

**Predictions** (val window 170k–200k):
- vs E006: FID lower (MSFlow: −17%; target ≤ 0.23 vs 0.253); R@3 and TMR about equal.
- Raw bone-length error clearly above 0 but small (< 1 cm); jerk about equal to E006.
- Foot sliding (after IK) about equal to E006 or worse: XYZ has no contact channels (contacts are re-derived by
  thresholds in IK). This is the main risk.
- Checks about equal to E006 (±5 points).

**Decision rule (same as E005b–E006, against E005d):** adopt XYZ + s = 5 as the default only if FID, R@3 or TMR is
clearly better beyond the CI and nothing is worse beyond its CI, including the pooled checks, jerk and foot sliding.
The E007-vs-E006 table is reported alongside as the representation effect, whatever the decision.

**If it loses:** research note §5: E008 = causal attention on 263-D. If foot sliding is the only blocker for both
E006 and E007, that becomes its own question (foot-contact loss / contact channel), not a reason to rerun.

## 6. Left to the builder
- Process-pool details for IK, and whether to convert or refuse `dump_steps`.
- Exact hook points for raw-XYZ metrics in the benchmark script (keep 263-D runs byte-identical).
- `compare.py` layout: reuse E006's, add a third column group and the raw-metric rows.
