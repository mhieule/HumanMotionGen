# E005 Qwen Text Encoder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train MDM for 200k steps with Qwen3-Embedding-4B text vectors (compressed to 512-D) instead of CLIP, differing from E003 only in those vectors, with checks and tracking.

**Architecture:** A store of precomputed caption embeddings under `mdm_assets/text_store/`; an import-time extension (`experiments/text_encoder/text_store.py`) that swaps MDM's `encode_text` for a lookup when `--text_store` is given; the E003 harness (launcher, evaluator queue, analysis) reused unchanged plus E005-specific launcher, status and comparison scripts.

**Tech Stack:** MDM (PyTorch 2.7.1, `baselines/mdm/.venv`), Qwen3-Embedding-4B via transformers 4.53.3 in `mdm_assets/pylibs_qwen` (store build only), numpy, matplotlib, tmux.

**Spec:** `docs/superpowers/specs/2026-12-03-e005-qwen-text-encoder-design.md`

## Global Constraints

- Every GPU script calls `torch.backends.cuda.enable_mem_efficient_sdp(False)` right after importing torch.
- `baselines/mdm` is never edited; all changes live in `experiments/`.
- Without `--text_store`, every script behaves exactly as today (E003 harness unaffected).
- Qwen revision `5cf2132abc99cad020ac570b19d031efec650f2b`, bf16, no instruction, last-token pooling, left padding.
- E005 input: L2-normalise raw 2560-D → PCA (fit on train-split captions, centred for fitting) top 512 → project **without** centring → scale so the mean norm over train captions equals CLIP's mean norm over train captions.
- E005 args = E003's training args + `--text_store <abs>/mdm_assets/text_store/qwen3-emb-4b/pca512 --num_steps 200000`, run dir `save/E005_qwen4b_text`.
- Tests are standalone scripts (`python <file>` exits non-zero on failure; no pytest in the venv), run from `baselines/mdm` with its venv.

## Review Focus

- A caption with trailing spaces or different case than in the files → must still be found exactly as the loader returns it (store keys are the loader's strings; the test compares with the loaders, G3).
- An E005 checkpoint evaluated by a script that forgot `install()` → must fail, not silently use CLIP (G6 test in Task 2).
- A store whose file was rebuilt or edited after the run started → hash mismatch must fail at model build (Task 2 test).
- A free-form visualization prompt not in the store → clear error naming the prompt, unless it is in the extras (Task 2 test).
- Resuming E005 after a crash → resumed model must load the store again from `args.json` (the restart loop in Task 5 uses the same args; covered by the guard).

---

### Task 1: Embedding store builder

**Files:**
- Create: `experiments/text_encoder/build_store.py`
- Test: `experiments/text_encoder/test_store.py`

**Interfaces:**
- Produces: directories `mdm_assets/text_store/{clip-vitb32-mdm, qwen3-emb-4b/raw, qwen3-emb-4b/pca512}` each with `embeddings.npy` (float32 `[N, D]`), `captions.json` (list[str]), `manifest.json` (keys: `encoder, revision, dim, n, sha256, built, source_sha256?, transform?, clip_mean_norm?`); `pca512/transform.npz` with `W [2560,512]`, `scale` (float).
- CLI: `build_store.py clip | qwen-raw | pca512 | add-extras --texts FILE`.
- Captions: all distinct first `#`-fields of `HumanML3D/texts/*.txt` plus `experiments/visualize/prompts.json` texts, sorted (deterministic row order shared by all three stores).

- [ ] **Step 1: Write `test_store.py`** with checks: `test_same_captions` (all three stores have identical `captions.json`, len ≥ 55,864); `test_clip_matches_live` (G2: 2,000 random captions, lookup vs MDM's `clip_encode_text` on a stock-built model, max abs diff ≤ 1e-3); `test_qwen_matches_probe` (G5a: rows of `raw` vs `mdm_assets/text_probe/text_qwen4b.pt` for 500 train captions, max abs diff / norm ≤ 2e-2); `test_pca512` (pca512 == scale·(l2norm(raw)·W) to 1e-5; mean norm over train captions == `clip_mean_norm` ± 1e-3; W columns orthonormal to 1e-4); `test_triples` (G5b: probe's triple pass rate on `raw` and on `pca512` within 73% ± 5 points); `test_hashes` (manifest sha256 == file sha256).
- [ ] **Step 2: Run it** — `.venv/bin/python ../../experiments/text_encoder/test_store.py` → fails (no store).
- [ ] **Step 3: Implement `build_store.py`.** CLIP: reuse MDM's `clip_encode_text` exactly (build a stock MDM model, call its method). Qwen: sort captions by token length, batch 64, store float32. pca512: `torch.pca_lowrank`-free exact PCA via eigendecomposition of the 2560×2560 covariance of l2-normalised train captions (train ids from `train.txt`), top 512 eigenvectors as `W`.
- [ ] **Step 4: Build** — `PYTHONPATH=../../mdm_assets/pylibs_qwen .venv/bin/python ../../experiments/text_encoder/build_store.py clip && … qwen-raw && … pca512`; rerun the test → all PASS.
- [ ] **Step 5: Commit** `build_store.py`, `test_store.py`.

### Task 2: Import-time extension

**Files:**
- Create: `experiments/text_encoder/text_store.py`
- Test: `experiments/text_encoder/test_text_store.py`

**Interfaces:**
- Consumes: store directories from Task 1.
- Produces: `install() -> None` (idempotent); `TextStore(path: str, allow_extras: bool=False)` with `lookup(texts: list[str]) -> torch.Tensor [B, 512]` and `.sha256: str`; model option `--text_store` (str, default `''`) in the `model` argument group; model buffer `text_store_sha` (uint8 tensor of the 64 hex chars).

- [ ] **Step 1: Write `test_text_store.py`:** `test_default_is_stock` (after `install()`, `train_args()` with no flag gives `text_store == ''` and a model whose state_dict equals a stock build with the same seed); `test_same_start` (G1: seed 10, `fixseed` → train loader → model with `--text_store …/pca512`; every tensor equals `save/E003_mdm50_baseline/model000000000.pt['model']` exactly except `text_store_sha`; `torch.get_rng_state()` equals that after a stock build in the same order); `test_lookup_shape` (`model.encode_text(['a person walks.'])` shape `[1,1,512]`, equals the store row); `test_missing_caption` (unknown text raises `KeyError` naming it); `test_guard` (G6: state_dict saved from a store model, loaded with `load_model_wo_clip` into a stock model → `AssertionError`); `test_hash_mismatch` (store with edited manifest sha → error at build); `test_no_clip` (`not hasattr(model, 'clip_model')` after build).
- [ ] **Step 2: Run** → fails (module missing).
- [ ] **Step 3: Implement `text_store.py`:** wrap `utils.parser_util.add_model_options` (adds `--text_store`), wrap `utils.model_util.get_model_args` (adds `text_store` kwarg), wrap `model.mdm.MDM.__init__` (stock init first; then if `text_store`: load store, assert dim 512, `del self.clip_model`, set `self.encode_text`, register buffer `text_store_sha`). Lookup: dict caption→row, tensor kept on CPU, rows moved to the model's device; output `.unsqueeze(0)` like CLIP.
- [ ] **Step 4: Run** → all PASS.
- [ ] **Step 5: Commit.**

### Task 3: Wire into the harness + coverage

**Files:**
- Modify: `experiments/baseline/train_instrumented.py` (before `import train.train_mdm`), `experiments/tier0/eval_tier0.py` (before `from utils.parser_util import …`), `experiments/baseline/val_loss.py` (before MDM imports), `experiments/visualize/sample_checkpoints.py` (before MDM imports; `allow_extras=True` path not needed now)
- Test: `experiments/text_encoder/test_coverage.py`

- [ ] **Step 1: Write `test_coverage.py`** (G3): iterate the train loader (`hml_mode='train'`), the val/test eval loaders (`'eval'`), the gt loaders and `save/loss_sets.pt`; every caption string MDM would receive is in the pca512 store.
- [ ] **Step 2: Add `from text_store import install; install()`** (with `sys.path` insert of `experiments/text_encoder`) to the four scripts.
- [ ] **Step 3: Run** `test_coverage.py` → PASS; run `test_text_store.py` again → PASS; run `eval_tier0.py` on E003's 200k checkpoint for 1 rep, 100 samples, and check it still runs (stock path).
- [ ] **Step 4: Commit.**

### Task 4: Training-path equivalence (G4)

**Files:**
- Create: `experiments/text_encoder/check_equivalence.sh` (adapted copy of `experiments/baseline/check_equivalence.sh`)

- [ ] **Step 1:** Runs of 200 steps into `save/_eq_e005/`: `stock_a`, `stock_b` (stock MDM via `scripts/fixed_attention.py`), `clipstore` (`train_instrumented.py --text_store …/clip-vitb32-mdm`). Same comparison and PASS rule as the baseline script (`clipstore` no further from `stock_a` than `stock_b` is: 3× margin on weights, loss to 5 decimals), plus `qwen` (`--text_store …/pca512`) reported only (expected to differ).
- [ ] **Step 2: Run** → `RESULT: PASS`.
- [ ] **Step 3: Commit.**

### Task 5: Launcher, tracking, launch

**Files:**
- Create: `experiments/text_encoder/run_e005.sh`, `experiments/text_encoder/status.sh`, `experiments/text_encoder/compare.py`, `experiments/text_encoder/after_run.sh`, `vault/60 Experiments/E005 - Qwen text encoder.md`
- Modify: `vault/60 Experiments/Experiment log.md` (one row/link)

**Interfaces:**
- `run_e005.sh`: like `run_e003.sh` (tmux `e005-train`, `e005-eval`, `e005-tb`; restart loop; code snapshot), E005 args from Global Constraints; `e005-eval` runs `watch.py --run save/E005_qwen4b_text --num_steps 200000`, then `after_run.sh`; `e005-tb` on port 6007 with `--logdir_spec E003:save/E003_mdm50_baseline,E005:save/E005_qwen4b_text`.
- `after_run.sh`: E003 test evaluation at 200k (raw + EMA, 20 reps, same names as watch.py's final jobs, into E003's `eval/test/`); `sample_checkpoints.py` for E005 steps 25k…200k, seeds 0–9, into `save/E005_qwen4b_text/vis_all`; then `compare.py`.
- `compare.py --a save/E003_mdm50_baseline --b save/E005_qwen4b_text`: writes `experiments/text_encoder/RESULTS.md` + `plots/compare.png`: per evaluated step ≤ 200k, both runs' FID/R@1/R@3/MM-Dist/Diversity (CFG 2.5 main, APG secondary), EMA and raw; window 170–200k means with 95% CIs; qualitative checks at 175k/200k for both (from `vis_all`) when present; the spec's predictions with a verdict each.
- `status.sh`: gate results (from a `gates.json` written by Tasks 1–4), tmux session states, last `train_log.jsonl` line (step, steps/s, ETA to 200k, loss) and E003's loss at the same step, evaluation queue (`watch.py --list`), then `compare.py --brief` to stdout.

- [ ] **Step 1:** Write the scripts; `compare.py` run on E003 vs E003 prints identical columns (smoke test).
- [ ] **Step 2:** Write the vault note (question, design link, predictions, how to check, results placeholder) and link it in the Experiment log.
- [ ] **Step 3:** Confirm the GPU is free (only the idle tmux sessions), then `experiments/text_encoder/run_e005.sh`; after 5 min `status.sh` shows steps advancing at ≈ E003's speed and the first loss close to E003's.
- [ ] **Step 4: Commit** scripts, note, plan status.
