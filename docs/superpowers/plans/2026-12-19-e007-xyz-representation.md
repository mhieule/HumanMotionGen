# E007 XYZ representation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train E007 = E006 (Qwen PCA-512 + tokens via cross-attention, s = 5) on normalised global XYZ joint positions instead of 263-D, with every eval/check script unchanged.

**Architecture:** A `--motion_rep {hml,xyz}` model option installed after `--noise_scale` by `text_store.install()`. It sets `njoints = 66` and wraps the (already noise-scaled) diffusion object: training converts the 263-D batch to normalised XYZ on the GPU; sampling runs on a 66-wide shape and converts the result back to normalised 263-D with HumanML3D's `process_file` IK in a CPU process pool. Raw (pre-IK) joints are kept on the diffusion object for raw physics metrics.

**Tech Stack:** PyTorch, MDM code base (`baselines/mdm`, its `.venv`), HumanML3D `motion_process`, the repo's `testlib.run` gate harness.

**Spec:** `docs/superpowers/specs/2026-12-19-e007-xyz-representation-design.md`

## Global Constraints
- Run all Python from `baselines/mdm` with `.venv/bin/python`; every GPU script disables mem-efficient SDPA (`torch.backends.cuda.enable_mem_efficient_sdp(False)`).
- Without `--motion_rep` (or `hml`) everything is byte-identical to E006/E005d: same weights, RNG, losses, no buffer, stock methods, no `raw_*` metrics.
- XYZ = `recover_from_ric(denormalised 263-D, 22)` → [T, 22, 3] → [T, 66] joint-major. Normalisation: per-feature mean (66), one std per axis (3) pooled over joints and frames; train split; `mdm_assets/xyz/{Mean,Std}.npy` (both saved as [66]) + `manifest.json`.
- 263-D normalisation = MDM's `dataset/HumanML3D/{Mean,Std}.npy`.
- IK: `process_file(joints, 0.002)` with the globals of `roundtrip_check.setup_process_file()`; last frame repeated.
- `--motion_rep xyz` refuses: geometric losses, `clip_denoised=True`, `init_image`/`skip_timesteps`, `dump_steps`.
- Gates go to `mdm_assets/text_store/gates.json` under `xyz.`; the launcher refuses to start unless X0–X7 passed.
- Run dir `save/E007_xyz_s5`, seed 10, 200k steps, lean eval, TensorBoard port 6012 overlaying E006 and E005d.

## Review Focus
- Garbage motions at early checkpoints (5k–20k) can make IK fail or return NaN: a failed sample must not crash eval; fall back to zeros, count failures, log the count (test in Task 2).
- Batches with mixed lengths (196 and 40 frames): IK only on valid frames, zero padding after (Task 2, X4).
- Callers pass shape `(B, 263, 1, T)`; the wrapper must sample `(B, 66, 1, T)` and return `(B, 263, 1, T)` (Task 2, X4).
- CFG wrapper model (`ClassifierFreeSampleModel`) and best-of-N wrapper pass through the same loop (Task 2: sample through `ClassifierFreeSampleModel`).
- `raw_xyz` accumulating across a long benchmark: the reader must clear it, and it must not grow on 263-D runs (Task 3).

---

### Task 1: Conversion functions and XYZ statistics

**Files:**
- Create: `experiments/xyz_rep/motion_rep.py` (conversion part), `experiments/xyz_rep/build_stats.py`
- Test: `experiments/xyz_rep/test_motion_rep.py` (X1, X2)

**Interfaces:**
- Produces in `motion_rep.py`:
  - `hml_to_xyz(raw: Tensor[..., T, 263]) -> Tensor[..., T, 66]` (denormalised in, metres out; batched, device-agnostic)
  - `setup_process_file() -> None` (module globals for `process_file`; also used as pool initializer)
  - `xyz_to_hml(joints: np.ndarray[T, 22, 3]) -> np.ndarray[T, 263] | None` (None on exception or non-finite output)
  - `XyzNorm(path=ROOT/'mdm_assets/xyz')` with `.mean`, `.std` (Tensors [66]), `.norm(x)`, `.denorm(x)`
- `build_stats.py`: writes `mdm_assets/xyz/Mean.npy`, `Std.npy`, `manifest.json` from `train.txt` clips in `new_joint_vecs`.

- [ ] Step 1: tests `test_X1_gpu_conversion_matches_numpy` (20 val clips, batched padded GPU `hml_to_xyz` vs per-clip `recover_from_ric` → max |Δ| < 1e-5 m on valid frames) and `test_X2_stats` (norm∘denorm max |Δ| < 1e-6; std has 3 distinct values repeated per joint; recompute over a random 10% of train clips: mean and std within 1% relative / 1 cm absolute).
- [ ] Step 2: run, expect FAIL (module missing).
- [ ] Step 3: implement `motion_rep.py` conversion part and `build_stats.py`; run `build_stats.py`.
- [ ] Step 4: run X1, X2 → PASS.
- [ ] Step 5: commit.

### Task 2: The option, the diffusion wrapper and guards

**Files:**
- Modify: `experiments/xyz_rep/motion_rep.py` (add `install()`, `xyz_diffusion(diffusion, norm263_mean, norm263_std, xyz_norm)`), `experiments/text_encoder/text_store.py` (`_install_tokens`: add `xyz_rep` to sys.path and call `motion_rep.install()` after `noise_scale.install()`)
- Test: `experiments/xyz_rep/test_motion_rep.py` (X0, X3-lite, X4, X5, X6)

**Interfaces:**
- Consumes Task 1.
- Produces: option `--motion_rep {hml,xyz}` (default `hml`) in the model group; `get_model_args` sets `njoints=66` for `xyz` and passes `motion_rep`; `MDM.__init__(…, motion_rep='hml')` registers buffer `motion_rep_xyz` (tensor 1.) only for xyz + load pre-hook refusing mismatches; diffusion attributes `motion_rep='xyz'`, `raw_xyz: list[np.ndarray[len,22,3]]` (appended per sample, caller clears), `ik_failures: int`.
- Wrapper behaviour: `training_losses(model, x263, t, …)` → `x = xyz_norm.norm(hml_to_xyz(x263 denorm))` reshaped `[B,66,1,T]` → inner. Sampling loops: replace `shape[1]` 263 → 66, run inner, denorm XYZ, IK valid frames in a `multiprocessing` pool (8 workers, `setup_process_file` initializer, created lazily, `spawn`-safe), renormalise with 263 stats, zero-pad, return `[B,263,1,T]` on the input device.

- [ ] Step 1: tests:
  - `X0_off_is_unchanged`: model/diffusion built from E006 `args.json` with no option and with `motion_rep='hml'`: identical state dicts and RNG state after build, no `motion_rep_xyz` buffer, diffusion methods are the noise-scale ones.
  - `X4_lengths_and_shapes`: xyz model, CFG model, batch lengths (196, 40): output shape (2,263,1,196); frames ≥ 40 of sample 2 are exactly 0; `len(raw_xyz)==2` with shapes (196,22,3),(40,22,3); training loss on a batch where padded frames are replaced by 1e3 equals the loss with zero padding (mask works).
  - `X5_composition_with_noise_scale`: stub model capturing input: network input = `sqrt(ᾱ) xyz_norm/5 + sqrt(1−ᾱ) ε` for fixed noise; loss = `25·MSE`; sampling with a stub predicting a fixed normalised XYZ `x̂/5` returns IK(5·x̂/5 …) i.e. the 263-D of that XYZ.
  - `X6_guards`: xyz ckpt → hml model refused; hml ckpt → xyz model refused; xyz s=5 → xyz s=1 refused; `clip_denoised=True`, `dump_steps=[1]`, `init_image` refused; `lambda_vel>0` refused.
  - `X3lite_roundtrip_via_wrapper`: 32 real test clips pushed through the wrapper's output path (normalised XYZ in) equal `roundtrip_check.roundtrip` output (max |Δ| < 1e-4 in normalised units).
  - `ik_failure_does_not_crash`: XYZ of all-NaN / all-zero joints → sample returned as zeros, `ik_failures` incremented.
- [ ] Step 2: run → FAIL.
- [ ] Step 3: implement.
- [ ] Step 4: run all → PASS (and the E006 noise tests N0–N6 still pass).
- [ ] Step 5: commit.

### Task 3: Raw-XYZ physics in the benchmark and the checks

**Files:**
- Modify: `experiments/tier0/eval_tier0.py` (after generation of each rep: if `getattr(diffusion,'raw_xyz',None)` is a list, compute `motion_stats.stats` on each, add `raw_<k>` for `PHYS_KEYS` to the rep, then clear), `experiments/visualize/sample_checkpoints.py` (after each sampling call: same, per sample, keys `raw_<k>` in `scores.json`, clear), `experiments/visualize/run_checks.py` (`physics()`: also average `raw_*` keys when present), `experiments/baseline/watch.py` (log any `raw_*` keys under the same TensorBoard groups if it filters by key list).
- Test: `test_X3b_raw_metrics_only_for_xyz` in `test_motion_rep.py`: static/source check that the hooks are guarded by the attribute, and a tiny run of the `sample_checkpoints` phys hook on a fake xyz diffusion yields `raw_bone_cm` while a 263-D diffusion yields none.

- [ ] Step 1: write the test; Step 2: FAIL; Step 3: implement; Step 4: PASS; Step 5: commit.

### Task 4: Full-scale checks X3 and X7, launcher

**Files:**
- Create: `experiments/xyz_rep/floor_check.py` (X3: test split eval loader, real motions → XYZ → wrapper output path → evaluator; FID vs original, R@3; PASS if FID < 0.002 and |ΔR@3| < 0.005), `experiments/xyz_rep/check_speed.sh` (X7: 200-step runs E006-config vs `--motion_rep xyz`; finite losses, steps/s ≥ 90% of the E006-config run; then one `eval_tier0` pass at 1 rep on the 200-step xyz checkpoint and one `sample_checkpoints` pass, both producing `raw_*` keys), `run_e007.sh`, `status.sh`, `after_run.sh` (copies of E006's with `E007_xyz_s5`, `--motion_rep xyz`, port 6012, `xyz.` gates, code snapshot incl. `xyz_rep`).
- [ ] Step 1: run `floor_check.py` → X3 PASS; Step 2: run `check_speed.sh` → X7 PASS; Step 3: commit; Step 4: `run_e007.sh`, confirm training logs steps and the eval session waits for checkpoints.

### Task 5: Comparison report (during the run)

**Files:** Create `experiments/xyz_rep/compare.py` (adapted from `experiments/noise_scale/compare.py`): E007 vs E006 (representation effect) and E007 vs E005d (decision), same tables, plus raw-metric rows, the 0.0004 floor noted, the predictions and decision rule from spec §5. Writes `experiments/xyz_rep/RESULTS.md`; `after_run.sh` calls it.
- [ ] Step 1: run it on partial results (≥ 50k) to make sure it works; Step 2: commit.
