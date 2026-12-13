---
tags: [meeting]
date:
course: Practical Course
with: Simon Giebenhain
---
# Meeting 06: per-word text features (E005b)

**Abbreviations:**
- **E003** = CLIP baseline (one CLIP vector per caption).
- **E005** = one Qwen3-Embedding-4B vector per caption.
- **E005b** = E005 + Qwen's per-word features.
- All runs: 200k steps, same seed / data order / starting weights, val split, EMA weights, CFG 2.5, unless noted.
- **TMR sim** = text–motion similarity from TMR. TMR shares training data with the evaluator, so treat it as a hint.

> [!summary] TL;DR
> 1. **E005 final (Qwen vector vs CLIP):** better on every text metric and on FID at 200k; kick with the right leg 35% → 65%. Order ("sit, then stand") and counting unchanged, as predicted.
> 2. **Qwen does give per-word features**, and they carry the order information that the single vector loses. **E005b** feeds them into MDM's existing encoder as extra tokens. That costs +1.7% parameters and ~20% per step.
> 3. **E005b beats E005 again:** FID 0.50 → **0.37**, R@3 0.818 → **0.836**, TMR 0.522 → **0.547** (all beyond the 95% CI; the test split agrees).
> 4. **Order prompts** (new: 12 two-step prompts with automatic checks): pooled pass rate 33% (E003) → 38% (E005) → **59%** (E005b). Caveat: only 2 of the 12 checks are validated on real motions.
> 5. **Not fixed:** counting (3 squats: 0% in every run), sit-*and*-stand-up again, and a small but steady **increase in foot sliding** with each text upgrade.
> 6. **Runtime: E005b took 19.8 h from launch to results** (17.7 h training with evaluation running alongside, plus 2.1 h of evaluation afterwards). Pure training would take ~10.3 h, so **evaluation is about half of the wall time**. The prompt checks are ~10× cheaper than one FID evaluation, which leads to the proposal in section 1b.
> 7. **E005c (learned 2560→512 projection instead of PCA, started at the PCA values), final:** about equal on FID, R@3 and TMR (test split: every metric within its CI); order checks slightly *worse* (−3.3 points). Not clearly better, so by our rule we **keep PCA**. First run on the new evaluation schedule: **13.4 h** from launch to final results (E005b: 19.8 h).

## Agenda
1. Status since Meeting 05 (E005 final, action items) + **1b. compute: what the evaluation costs**
2. Per-word features from Qwen → E005b design
3. E005b results: benchmark
4. E005b results: order prompts + videos
5. **E005c: learned projection instead of PCA (interim)**
6. Questions / plan

---

## 1. Since Meeting 05

**E005 final, 170k–200k window vs E003:**

| | E003 CLIP | E005 Qwen vector | Δ [95% CI] |
|---|---|---|---|
| FID ↓ | 0.691 | 0.501 | −0.19 [−0.22, −0.16] |
| R@3 ↑ | 0.768 | 0.818 | +0.05 [+0.04, +0.06] |
| TMR sim ↑ | 0.446 | 0.522 | +0.08 [+0.07, +0.08] |
| Foot slide cm/s ↓ | 7.02 | 7.21 | +0.19 [+0.08, +0.29] **worse** |

![[99 Attachments/meeting05/e005_checks_vs_e003.png]]

**Prompt checks, E003 → E005** (20 samples each, same noise):
- **Better:**
  - CCW circle 30% → 85%
  - Crawl, then stand up 10% → 70%
  - Stairs up and down 40% → 100%
  - **Kick with the right leg 35% → 65%**
- **Unchanged:**
  - 3 squats 0% → 0%
  - 3 jumps 25% → 30%
  - Sit down, then stand up 10% → 15% (this was predicted: the probe showed order is not in any single vector)
- **Worse:** jumping jack 75% → 20%.

**Action items from Meeting 05:**
- [x] Finish E005 to 200k
- [ ] Metric-vs-perception analysis: still open
- [x] Does Qwen give one embedding per text or per word? **Per word** → E005b (section 2)
- [~] Expand the joint checks: **+12 order checks** (section 4). They are not in the training eval yet.
- [~] Clip length: the order prompts use 9.8 s (196 frames). The 18-prompt set has not been re-checked.
- [x] Measure the GPU / eval cost → section 1b
- [ ] HumanML3D caption audit, full 2560-D text vector, MMDiT reading, flow matching: not started

## 1b. Compute: what the evaluation costs (measured on E005b)

**Runtime of E005b, launch to results: 19 h 48 min** (E005: ~17 h)

| Phase | Clock | Duration |
|---|---|---|
| Training 0 → 200k, with checkpoint evaluations running alongside on the same GPU | 01:16 → 19:00 | 17 h 43 min |
| Evaluation of the final checkpoint (val, test split, APG) | 19:00 → 21:00 | 2 h 00 min |
| Prompt sampling (18 + 12 prompts) + comparison report | 21:00 → 21:05 | 5 min |

- **Training alone** runs at 5.4 steps/s, so 200k steps would take **~10.3 h**.
- **With the evaluations sharing the GPU** it averaged 3.1 steps/s. **Evaluation is ~half of the total wall time.**

**Evaluations during and after training** (90 jobs, 12.5 GPU-hours in total):

| Evaluation | What it measures | When | Cost per run | Runs | Total |
|---|---|---|---|---|---|
| Val, CFG 2.5, **raw** weights (1000 motions × 3 reps) | FID, R-precision, MM-Dist, Diversity, TMR sim, foot sliding | every 5k to 50k, then every 10k | 9.9 min | 25 | 4.1 h |
| Same, **EMA** weights | same | same | 9.9 min | 25 | 4.1 h |
| Held-out denoising loss (val) | loss | same | 3.2 min | 30 | 1.6 h |
| Val with the APG sampler, raw + EMA | same as val | every 50k | 9.2 min | 8 | 1.2 h |
| Test split, raw + EMA (20 reps) | final numbers | 200k | 45 min | 2 | 1.5 h |
| **Prompt checks: 18 prompts × 10 seeds** | joint checks + TMR sim | after training (8 checkpoints) | **~20 s** | | |
| **Order checks: 12 prompts × 10 seeds** | joint checks + TMR sim | after training (2 checkpoints) | **~16 s** | | |

The evaluation costs above are measured while sharing the GPU with training; with the GPU to itself, one val evaluation takes ~6.7 min. The prompt- and order-check times were measured with the GPU to itself.

**How cheap are the deterministic checks?**
- **The checks themselves cost nothing:** 250 samples are checked in 0.04 s (NumPy on joint positions).
- **The cost is sampling the motions:** 50 denoising steps × 2 for CFG, one batch per seed.
- **All 30 prompts × 10 seeds take ~40 s per checkpoint.** That is about **10× cheaper than one FID evaluation** and about **25× cheaper than the current bundle per checkpoint** (val loss + raw + EMA, ~16 min with the GPU to itself).

> [!tip] Proposal: evaluation schedule for every 200k run from now on
> Follows Simon's rule: be careful with compute, run FID rarely and the deterministic checks often.
>
> | What | When | Cost |
> |---|---|---|
> | **30 prompts × 10 seeds** (18-prompt + 12 order checks, TMR sim) | **every 5k** (40×) | ~40 s each → **0.5 h** |
> | FID, R-precision, MM-Dist, Diversity, TMR, foot sliding (val, **EMA only**) + held-out loss | 50k, 100k, 150k + **170k, 180k, 190k, 200k** | ~7 min each → **0.8 h** |
> | Test split (**EMA only**) | 200k | **0.75 h** |
> | ~~Raw-weight val, APG val, held-out loss at every checkpoint~~ | dropped | saves ~7 h |
>
> **≈ 12.5 h per run instead of 19.8 h (−35%).** The 170k–200k window for the decision rule is kept.
> Read the checks as trends over several checkpoints, because a single checkpoint moves ±15% by chance. FID and R@3 still decide at the end.

## 2. Per-word features → E005b

**Is the information there?** Qwen3-Embedding-4B is a decoder. Its sentence vector is the hidden state of the last token, but every word piece also has its own 2560-D hidden state, available from each of 37 layers.

![[99 Attachments/meeting06/qwen_token_features.png]]

- Captions are 16.5 tokens on average (median 14).
- 0.14% are longer than 64 tokens. For those we keep the **last** 64 (dropping the first words), so the end token, the only one that has read the whole caption, stays in. The sentence vector always uses the full caption.

**Design: one change against E005.**
```
E005 : [ cond ]                         [ frame_1 … frame_196 ]
E005b: [ cond ] [ word_1 … word_T ]     [ frame_1 … frame_196 ]     (same 8-layer encoder, self-attention)
cond = timestep + pooled Qwen vector (exactly as E005)
word_i = Linear_new( PCA512( Qwen last layer, token i ) ) + learned position_i + type vector
```
- **Word features:** last layer, PCA to 512 dimensions, fitted on 739k training tokens (keeps 87.7% of the variance), scaled to CLIP's length like E005.
- **Masking:**
  - Padded word slots are masked.
  - With CFG's 10% text dropout, all word tokens are masked too, so the unconditional model is exactly E005's. Verified: the outputs for two different captions differ by 1e-6.
- **Checked before the run (8/8):**
  - With the tokens switched off, training is **bit-identical** to E005.
  - Same starting weights: the new layers are drawn from their own seed.
  - E005 and E005b checkpoints refuse to load into each other.
- **Cost:** +296k parameters (+1.7%), −20% steps/s (longer attention sequence).
- **Decisions:**
  - D1: tokens go into the existing encoder, not a new cross-attention.
  - D2: keep the pooled vector as the cond token.
  - D3: use the last layer.
  - D4: PCA-512 as in E005.
  - D5: no pre-tests.
- **Decision rule, written before the run:** keep the token path if the pooled order checks improve beyond their CI and neither FID nor R@3 is worse beyond its CI. → **met**
- Spec: `docs/superpowers/specs/2026-12-09-e005b-qwen-token-text-design.md` · full results: `experiments/text_tokens/RESULTS.md`

## 3. E005b: benchmark

![[99 Attachments/meeting06/e005b_vs_e005.png]]

**170k–200k window** (4 checkpoints × 3 reps). The CI is for Δ E005b − E005:

| | E003 CLIP | E005 Qwen vector | **E005b + tokens** | Δ E005b − E005 [95% CI] |
|---|---|---|---|---|
| FID ↓ | 0.691 | 0.501 | **0.374** | −0.127 [−0.154, −0.100] |
| R@1 ↑ | 0.475 | 0.528 | 0.535 | +0.007 [−0.003, +0.017] ≈ |
| R@3 ↑ | 0.768 | 0.818 | **0.836** | +0.018 [+0.011, +0.024] |
| MM-Dist ↓ | 3.149 | 2.895 | **2.781** | −0.114 [−0.137, −0.090] |
| Diversity | 10.56 | 10.51 | 10.42 | −0.10 [−0.20, +0.01] ≈ |
| TMR sim ↑ | 0.446 | 0.522 | **0.547** | +0.025 [+0.021, +0.029] |
| Foot slide cm/s ↓ | 7.02 | 7.21 | 7.28 | +0.08 [−0.02, +0.17] ≈ |

**Test split, 200k** (20 reps):
- FID 0.752 → 0.524 → **0.420**
- R@1 0.471 → 0.525 → **0.545**
- R@3 0.772 → 0.822 → **0.835**
- Foot slide 7.09 → 7.35 → **7.50** (E005b − E005: +0.15 [+0.06, +0.24], **worse**)

**Takeaways**
- **Ahead from the first checkpoint on:** E005b leads on FID, R@3 and TMR at every checkpoint from 5k, unlike E005, which started slower.
- **About 2× faster to the same level:** E005b reaches E005's 200k FID (0.47) at ~85k steps.
- **The gain is in what the model does with the text, not in fitting the data:** the held-out denoising loss is the same (0.0745 vs 0.0753).
- **Secondary settings:**
  - **Raw weights:** FID about equal (0.51 vs 0.53), R@3 and TMR better. The FID gain shows only with EMA.
  - **APG sampler:** FID 0.39 → 0.27, but foot sliding +0.8 cm/s.

## 4. E005b: order prompts

**New check set:** 12 prompts of the form "A, then B", with the mirrored "B, then A" for each. An automatic check on the joints asks whether event A happens before event B; the checks used are listed in the table below.
- 9.8 s clips, seeds 0–9 at 175k and 200k: 20 samples per run, same noise in all three runs.
- **Validation:** each check was run on real HumanML3D motions whose captions describe the two events in a given order. A good check passes when the caption's order matches its own and fails when it is the reverse.
  - Only **walk → sit** (95% / 0%) and **jump → walk** (86% / 5%) pass this.
  - The other checks have too few matching motions, or detect events poorly (walk/run speed, arm raises).

![[99 Attachments/meeting06/order_checks.png]]

| Prompt | Check | E003 | E005 | E005b |
|---|---|---|---|---|
| walk, then sit ✓ | walking before sitting | 100% | 100% | 100% |
| jump in place, then walk ✓ | jumps before walking | 15% | 5% | **50%** |
| walk, then jump | walking before jumps | 15% | 10% | 0% |
| sit down, then stand up and walk | sitting before walking | 0% | 60% | **100%** |
| wave (right hand), then walk | arm at/above shoulder before walking | 0% | 5% | **80%** |
| walk, then wave | walking before arm up | 95% | 80% | 95% |
| turn right, then left | right turn ≥ 45° first | 30% | 40% | **90%** |
| turn left, then right | left turn ≥ 45° first | 40% | 25% | 50% |
| raise L arm, then R arm | L arm up first | 5% | 25% | 10% |
| raise R arm, then L arm | R arm up first | 30% | 10% | 25% |
| walk, then run | speeds up ≥ 1.3× | 0% | 0% | 5% |
| run, then walk | slows down ≥ 1.3× | 65% | 100% | 100% |
| **all 12 pooled** | | 33% | 38% | **59%** (Δ vs E005 +20 [+12, +29]) |

✓ = check validated on real motions (see above).

**What the old models do instead: often only one of the two actions.** Pelvis distance from start to end, in % of samples that move > 1 m:
- **"Jump, then walk":** E003 45%, E005 50%, **E005b 95%**. The single-vector models mostly jump in place and never walk off.
- **"Sit, then stand up and walk":** E003 10%, E005 90%, E005b 100%.
- **"Wave, then walk":** E005 walks in every sample but waves *while* walking (see the video). E005b waves first, then walks.

### Videos (200k; columns E003 / E005 / E005b, rows = seeds 0–3; title green ✓ / red ✗ = automatic check)
Skeleton colours: left = blue, right = red. Orange line = pelvis path, green dot = start.

#### "a person jumps up and down in place, then walks forward." (validated check)
![[99 Attachments/meeting06/runs_jump_walk.mp4]]

#### "a person waves with their right hand, then walks forward."
![[99 Attachments/meeting06/runs_wave_walk.mp4]]

#### "a person turns right, then turns left."
![[99 Attachments/meeting06/runs_right_left.mp4]]

#### "a person sits down, then stands up and walks forward."
![[99 Attachments/meeting06/runs_sit_walk.mp4]]

#### Reverse orders (should not get worse)
![[99 Attachments/meeting06/runs_walk_wave.mp4]]
![[99 Attachments/meeting06/runs_walk_jump.mp4]]

**18-prompt set, E005 → E005b** (20 samples each):
- **Better:**
  - Crawl, then stand up: 70% → 100% (Δ +30 [+10, +50])
  - CCW circle: 85% → 100%
  - Kick with the right leg: 65% → 85% (CI includes 0)
  - TMR sim: juggling 0.32 → 0.55, jump-over 0.66 → 0.80
- **Not better:**
  - 3 squats: 0% → 0%
  - 3 jumps: 30% → 20%
  - Sit down, then stand up again: 15% → 10%
  - Jumping jack: 20% → 20% (the regression from E005 stays)

#### "a person kicks with their right leg and then punches with their left hand."
![[99 Attachments/meeting06/runs_kickpunch.mp4]]

#### "a person walks forward while juggling."
![[99 Attachments/meeting06/runs_juggle.mp4]]

### Caveats
- **One seed per run.** The paired noise makes the comparison sharper, but it isn't a second training run.
- **Only 2 order checks are validated.** On those two:
  - walk → sit is at the ceiling (100%) for all three runs.
  - jump → walk carries the evidence: 5% → 50%.
  - The largest gains (wave → walk, turn R → L) come from unvalidated checks. The videos support them, but they aren't proven.
- **Not every order got better:** walk → jump 10% → 0%, and L arm → R arm 25% → 10% (both within noise).
- **Foot sliding** rises with each text upgrade (test: 7.09 → 7.35 → 7.50 cm/s).
- **Training randomness isn't paired with E005 after step 0:** the longer sequence changes the noise and dropout draws. Data order and starting weights are paired.

## 5. E005c: learned projection instead of PCA (final, 200k)

**Question (Meeting 05 action item):** does a learned linear projection beat the fixed PCA?

**Design:**
```
E005b:  Qwen 2560 → L2 → PCA (fixed)            → Linear 512→512 → MDM   (sentence vector and word tokens)
E005c:  Qwen 2560 → L2 → Linear 2560→512 (learned) → Linear 512→512 → MDM
```
- The new layers **start at exactly the PCA values**, so at step 0 E005c is E005b. Checked: the outputs differ by at most 1.4e-5, every shared weight is identical and the random state is identical.
- **What differs is only that the projection may learn**, including directions PCA discarded (4% of the variance for the sentence vector, 12% for the word features).
- Same seed and data order as E005b. +2.6M parameters (+14%).
- **Rule (decided before the run):** adopt the learned projection only if it is *clearly* better (FID, R@3 or TMR beyond the CI, nothing worse); otherwise keep PCA for simplicity.
- **First run on the new evaluation schedule** (section 1b): checks every 5k, FID on EMA weights only at 50k/100k/150k/170k–200k. E005b's 40 checkpoints were back-filled with the same checks, so the comparison is paired per sample.

![[99 Attachments/meeting06/e005c_vs_e005b.png]]

**Benchmark, window 170k–200k** (val, EMA, 4 checkpoints × 3 reps):

| | E005b (PCA) | E005c (learned) | Δ [95% CI] |
|---|---|---|---|
| FID ↓ | 0.374 | 0.368 | −0.007 [−0.031, +0.017] ≈ |
| R@1 ↑ | 0.535 | 0.545 | +0.010 [+0.005, +0.015] |
| R@3 ↑ | 0.836 | 0.836 | +0.000 [−0.006, +0.007] ≈ |
| MM-Dist ↓ | 2.781 | 2.760 | −0.021 [−0.034, −0.008] |
| TMR sim ↑ | 0.547 | 0.550 | +0.003 [+0.000, +0.006] |
| Foot slide cm/s ↓ | 7.28 | 7.22 | −0.07 [−0.13, −0.01] |
| Held-out loss | 0.0536 | 0.0537 | same (200k) |

**Test split, 200k** (20 reps): every metric within its CI. FID 0.420 → 0.406, R@3 0.835 → 0.834, TMR 0.543 → 0.544, foot sliding 7.50 → 7.41.

**Checks, 170k–200k** (7 checkpoints × 300 samples, same noise):

| | E005b (PCA) | E005c (learned) | Δ [95% CI] |
|---|---|---|---|
| 18-prompt checks | 71% | 71% | +0.1 [−1.5, +1.8] ≈ |
| Order checks, all 12 | 61% | 57% | **−3.3 [−6.2, −0.2]** |
| … the 2 validated | 76% | 69% | −6.4 [−14.3, +1.4] ≈ |
| … the 10 unvalidated | 58% | 55% | −2.7 [−6.0, +0.6] ≈ |
| TMR, 18 prompts | 0.706 | 0.695 | **−0.012 [−0.017, −0.007]** |

**How far the projections moved from PCA:** 15–16% by 200k (I predicted < 10%). 8–11% of the weight now lies in directions PCA had discarded. So the model does use the extra information, but it makes no measurable difference.

**Takeaways:**
- **About equal**, as predicted: FID, R@3, held-out loss and the whole test split are unchanged. The small differences point both ways (R@1, MM-Dist, TMR and foot sliding slightly better on val; TMR on the 18 prompts and the order checks slightly worse), which is what no real difference looks like.
- **Decision rule → keep PCA:** not clearly better, and the order checks lean worse. PCA is also simpler: no 4.5 GB raw store, 2.6M fewer parameters.
- **The new evaluation schedule worked:** 13.4 h from launch to final results (E005b: 19.8 h), including ~35 min of E005b's back-fill sharing the GPU.
- **Side finding:** a bug in the held-out-loss script (it cached the text embeddings before loading the checkpoint) made E005c look worse at first. It is fixed; older runs' numbers are unchanged.

## 6. Questions for Simon
- **Eval schedule (section 1b):** prompt checks every 5k and FID on EMA weights only at 7 checkpoints, cutting a 200k run from 19.8 h to ~12.5 h. OK, or should FID be even rarer, e.g. only the 170k–200k window?
- **New default:** is E005b (Qwen vector + word tokens) the new default text conditioning for the next Tier 1 runs? Or do we first compare it with cross-attention / MMDiT-style joint attention?
- **Screening rule:** by the Meeting 05 rule, E005b counts as "promising". Continue it to 400k (E003 has a 400k reference; E005 doesn't), or run a second seed at 200k first?
- **Order checks:** worth building a properly validated order set from HumanML3D's two-event captions, and making it part of the regular eval?
- **Foot sliding:** small but steady increase with each text upgrade. Tackle it now (e.g. a foot-contact loss) or later?
- **E005c:** "learned projection ≈ PCA" closes the PCA question for now. OK to keep PCA, or is it worth a version with a smaller learning rate for the projection (Adam moves a 2560-input layer faster), or with all 2560 dimensions going straight into the model?
- **Ablations worth the GPU time?**
  - Tokens only, no pooled cond vector (D2).
  - A middle layer instead of the last (D3).
  - All 2560 dimensions.
- **Counting** (3 squats) is still 0% in every run, and neither encoder nor training length helps. Is the clip length the limit, the data (how many "three times" captions are there?), or something else?

## Plan for the next 1–2 weeks (proposal)
1. Decide the default text path: E005b with PCA (E005c: a learned projection isn't clearly better), unless Simon prefers a cross-attention comparison first.
2. Switch to the new evaluation schedule (proposal in section 1b) for every run from now on: ~12.5 h instead of 19.8 h per 200k run.
3. HumanML3D caption audit; count the order and counting captions.
4. Next Tier 1 run on top of the new default.

## Notes

## Decisions

## Action items
- [ ] 

---
*Reproduce:*
- `experiments/text_tokens/run_e005b.sh` (training + evaluation + post-run steps)
- `experiments/text_tokens/compare.py` → `RESULTS.md`
- Figures: `experiments/text_tokens/meeting_figures.py`
- Videos: `experiments/text_tokens/render_runs.py --set order --keys jump_walk wave_walk right_left sit_walk walk_wave walk_jump` and `--set vis_all --keys kickpunch juggle`
