---
tags: [meeting]
date:
course: Practical Course
with: Simon Giebenhain
---
# Meeting 05: what the E003 baseline actually generates

**Main abbreviations:** E003 = our MDM-50 baseline run (released recipe, 750k steps). GT = ground-truth motion from the HumanML3D test set. TMR = text–motion retrieval model; "TMR sim" = cosine similarity between the prompt and the generated motion (higher = better match; it shares training data with the benchmark evaluator, so treat it as a hint, not proof).

## Agenda
1. Looking at the baseline: 200k vs. 600k vs. 750k on 18 hard prompts
2. Is 200k steps enough? All 30 checkpoints, 10 samples per prompt
3. What this means for the Tier 1 plan
4. Text encoder: training-free probe (CLIP vs Qwen) and the first Tier 1 run, E005 (Qwen text vector)

---

## 1. Looking at the baseline

**Setup.** EMA weights of E003 at 200k (our proxy length, 10 h), 600k and 750k (end of the run). MDM's default sampler (DDPM 50 steps, CFG 2.5). 18 prompts: 11 test-set captions shown next to their GT motion, 7 free-form prompts not in the data. 2 seeds per prompt; **each seed starts from identical noise at every checkpoint**, so differences come only from the weights. Videos: rows = seeds, columns = [GT] + checkpoints. Skeleton: **left side blue, right side red**; orange line = pelvis path on the floor, green dot = start.

**Benchmark numbers for the same weights** (val, 1000 motions × 3 reps, from [[E003 - MDM-50 baseline training run]] / `experiments/baseline/RESULTS.md`):

| Checkpoint | Training time | FID ↓ | R@3 ↑ | MM-Dist ↓ | Diversity | TMR sim ↑ | Foot slide cm/s ↓ |
|---|---|---|---|---|---|---|---|
| 200k | 10 h | 0.655 ± 0.005 | 0.776 | 3.105 | 10.58 | 0.451 | 7.0 |
| 600k | 30 h | 0.516 ± 0.029 | 0.795 | 3.043 | 10.43 | 0.484 | 6.3 |
| 750k | 37.5 h | 0.490 ± 0.040 | 0.798 | 3.033 | 10.47 | 0.488 | 6.3 |

**TMR sim per prompt** (mean of 2 seeds; bold = best when the spread is ≥ 0.05):

| Prompt | Tests | GT | 200k | 600k | 750k |
|---|---|---|---|---|---|
| a person does a jumping jack in place. | easy control (common action) | 0.71 | 0.77 | 0.78 | 0.79 |
| a person walks in a counterclockwise circle. | direction of a path | 0.86 | 0.72 | 0.87 | **0.88** |
| a person slowly waves with their left hand twice | left/right + counting | 0.84 | 0.83 | 0.85 | 0.86 |
| a man squats deeply three times while raising bo… | counting | 0.91 | 0.82 | 0.86 | 0.87 |
| a man takes one step back, sits down, then stand… | 4-step sequence | 0.73 | 0.78 | 0.80 | **0.84** |
| a person runs forward and jumps over something, … | long dynamic sequence | 0.64 | 0.65 | 0.68 | **0.75** |
| someone crawls across the floor then stands up. | rare pose (on the floor) | 0.54 | 0.46 | 0.56 | **0.61** |
| a person walks up stairs turns left and walks ba… | implied scene geometry | 0.65 | 0.78 | 0.80 | 0.82 |
| a person walks like a zombie confused throughout… | style | 0.50 | 0.65 | 0.66 | 0.68 |
| a person is playing the violin. | fine upper-body action | 0.87 | 0.66 | **0.84** | 0.83 |
| a person swims freestyle. | rare action (2 test motions) | 0.89 | 0.89 | 0.88 | 0.88 |
| a person kicks with their right leg and then pun… | left/right composition (not in test set) | — | 0.60 | 0.60 | 0.61 |
| a person jumps three times, then turns left and … | counting + sequence | — | 0.49 | **0.54** | 0.45 |
| a person does a cartwheel. | rare acrobatics (0 test motions) | — | 0.58 | 0.59 | **0.65** |
| a person does a backflip. | rare acrobatics | — | **0.66** | 0.59 | 0.61 |
| a person walks slowly and sadly with their head … | style / emotion | — | 0.49 | **0.52** | 0.25 |
| a person walks forward while juggling. | two simultaneous actions | — | 0.33 | **0.58** | 0.45 |
| a person jogs in a figure eight. | complex path, long motion | — | 0.59 | 0.61 | 0.64 |
| **Mean, all 18** | | | 0.65 | 0.70 | 0.69 |
| **Mean, 11 with GT** | | 0.74 | 0.73 | 0.78 | 0.80 |

### Summary
- **200k → 600k is a visible gain**, mostly on prompts that need something specific: walking direction, getting down and back up, fine arm movement (violin). It matches the FID drop 0.655 → 0.516.
- **600k vs. 750k: no consistent difference**, same as FID (within the CI). Mean TMR 0.70 vs. 0.69.
- **Fails at every checkpoint (so it isn't a training-length problem):**
  - **Counting.** "Squats three times": the GT has 3 deep squats; the samples have 0–2. "Jumps three times": 1–4 jumps.
  - **Left/right in a composed prompt.** "Kicks with their **right** leg": all 6 samples kick high with the **left** leg. A plain "wave with the left hand" is correct even at 200k.
  - ~~Second half of long sequences~~ *(corrected: the jump-over samples do turn around; see that prompt below).*
  - **Acrobatics**: cartwheel and backflip go upside down, but not as a clean cartwheel or flip.
- **The text-side metrics miss some of these errors.** At 200k the counterclockwise circle is walked **clockwise** (seed 0) or barely curves (seed 1), yet TMR sim is 0.72. Direction, counts and left/right are what TMR / R-precision see least.

### Videos, by prompt

#### Direction: "a person walks in a counterclockwise circle."
![[99 Attachments/meeting05/cmp_ccw.mp4]]
Total turning of the walking direction: GT −316°. 200k: **+388° (wrong way)** / +23° (no circle). 600k: −368° / −347°. 750k: −360° / −321°. Clearest 200k-vs-later difference.

#### Rare pose + sequence: "someone crawls across the floor then stands up."
![[99 Attachments/meeting05/cmp_crawl.mp4]]
Pelvis height at the end (GT 0.96 m): 200k **0.47 / 0.49 m (never stands up)**; 600k 0.95 / 0.95; 750k 0.97 / 1.04. All checkpoints get down on the floor.

#### Fine upper body: "a person is playing the violin."
![[99 Attachments/meeting05/cmp_violin.mp4]]
TMR sim 200k 0.66, 600k 0.84, 750k 0.83 (GT 0.87).

#### Left/right composition: "a person kicks with their right leg and then punches with their left hand."
![[99 Attachments/meeting05/cmp_kickpunch.mp4]]
Highest ankle rise: **left** 1.35–1.61 m in all 6 samples; right 0.06–0.12 m in 4 of 6 (0.96 and 1.12 m in the other two, both seed 1). The wrong leg kicks at every checkpoint.

#### Left/right, simple: "a person slowly waves with their left hand twice"
![[99 Attachments/meeting05/cmp_lefthand.mp4]]
Left wrist goes above the shoulder in every sample, the right arm stays down: correct side at all checkpoints. Count the waves by eye.

#### Counting: "a man squats deeply three times while raising both arms…"
![[99 Attachments/meeting05/cmp_squat3.mp4]]
Deep squats (pelvis drop > 15 cm): GT 3. 200k 0 / 2, 600k 1 / 1, 750k 1 / 2.

#### Counting + sequence: "a person jumps three times, then turns left and walks away."
![[99 Attachments/meeting05/cmp_jump3walk.mp4]]
Jumps detected: 200k 1 / 3, 600k 1 / 2, 750k 1 / 4. Lowest TMR of all prompts at 750k (0.45).

#### Long sequence: "a person runs forward and jumps over something, then turns around and jumps back over it."
![[99 Attachments/meeting05/cmp_jumpover.mp4]]
*Corrected.* A first version of this note said the 600k/750k samples skip the turn-around, based on how much the walking direction turns. That measure misses turns on the spot: the body's facing direction changes by 125–226° in all six samples, so they do turn around. Whether they jump *back* is unclear by measurement (even the GT ends only 26% of the way back to its start); judge by eye.

#### 4-step sequence: "a man takes one step back, sits down, then stands up and takes one step forward"
![[99 Attachments/meeting05/cmp_sitstand.mp4]]

#### Implied scene: "a person walks up stairs turns left and walks back down stairs."
![[99 Attachments/meeting05/cmp_stairs.mp4]]
Pelvis height range: GT 0.93 m, 600k/750k 0.85–0.92 m, 200k 0.87 / 0.54 m. The model climbs invisible stairs.

#### Easy control: "a person does a jumping jack in place."
![[99 Attachments/meeting05/cmp_jjack.mp4]]

#### Style: "a person walks like a zombie…"
![[99 Attachments/meeting05/cmp_zombie.mp4]]

#### Style / emotion: "a person walks slowly and sadly with their head down." (free-form)
![[99 Attachments/meeting05/cmp_sad.mp4]]
TMR sim drops at 750k (0.25 vs. 0.52 at 600k). Check by eye whether the head-down posture is really gone or TMR is noisy here.

#### Rare action: "a person swims freestyle."
![[99 Attachments/meeting05/cmp_swim.mp4]]
Body horizontal at all checkpoints (torso 82–96° from vertical, GT 85°). Only 2 test motions; probably close copies of training motions.

#### Acrobatics (no test motions): "a person does a cartwheel." / "a person does a backflip."
![[99 Attachments/meeting05/cmp_cartwheel.mp4]]
![[99 Attachments/meeting05/cmp_backflip.mp4]]
Head below pelvis for 37–63 frames in all cartwheel samples (handstand-like), but no sideways wheel. Backflip: inverted in 5 of 6 samples (not 600k seed 0).

#### Two actions at once: "a person walks forward while juggling."
![[99 Attachments/meeting05/cmp_juggle.mp4]]

#### Complex path: "a person jogs in a figure eight."
![[99 Attachments/meeting05/cmp_fig8.mp4]]
A figure eight should have ~0° net turning (two loops in opposite directions); the samples have −50° to −600°.

### How the same samples develop over training (seed 0, 25k → 750k)
![[99 Attachments/meeting05/progress_ccw.mp4]]
![[99 Attachments/meeting05/progress_sitstand.mp4]]
![[99 Attachments/meeting05/progress_violin.mp4]]
![[99 Attachments/meeting05/progress_juggle.mp4]]

Mean TMR sim over all 18 prompts × 2 seeds: 25k 0.25 · 50k 0.53 · 100k 0.61 · 200k 0.65 · 400k 0.71 · 600k 0.70 · 750k 0.69.

### Caveats
- 2 seeds per prompt, 18 prompts: single cases, not statistics. The numbers in the notes (turning, counts, heights) are simple measurements on the joints, to support what the videos show.
- TMR and the benchmark evaluator were trained on the same HumanML3D train split.

## 2. Is 200k steps enough? Every 25k checkpoint, 10 samples per prompt

**Setup.** The same 18 prompts, now sampled from **all 30 checkpoints** (25k, 50k, … 750k; EMA, CFG 2.5) with **10 seeds each**. Same noise per seed at every checkpoint. Each prompt that has a measurable point gets an automatic **pass/fail check** on the joints (e.g. "turns ≥ 180° counterclockwise", "ends standing after being on the floor", "the right ankle rises, not the left"). Every check passes on the prompt's own GT motion. 14 prompts have a check; violin, sad walk, juggling, figure eight and jump-over have none (no reliable measurement), so they count through TMR sim only.

![[99 Attachments/meeting05/checks_over_training.png]]

**Answer: 200k is not converged qualitatively, but it's on the plateau's ramp.** The pooled pass rate climbs 22% (25k) → 55% (200k) → ~68% at 325–350k and stays flat after that; mean TMR sim reaches its plateau (~0.70) at ~400k. So 200k gets about 70% of the way from 25k to the plateau. The qualitative plateau (~350–400k, 17–20 h) comes earlier than FID's (EMA FID 0.655 at 200k, 0.620 at 400k, 0.490 at 750k).

Proxy window (175–225k, 30 samples per prompt) vs. end of the run (675–750k, 40 samples); ✱ = 95% CI excludes 0:

| Prompt | Check | Pass 175–225k | Pass 675–750k | Δ [95% CI] | TMR 175–225k | TMR 675–750k | Δ TMR [95% CI] |
|---|---|---|---|---|---|---|---|
| a person does a jumping jack in place. | jumps, both hands above the head | 80% | 48% | +33% [+10%, +52%] ✱ | 0.74 | 0.75 | -0.01 [-0.03, +0.01] |
| a person walks in a counterclockwise circle. | turns ≥ 180° counterclockwise | 37% | 100% | -63% [-80%, -47%] ✱ | 0.71 | 0.83 | -0.12 [-0.16, -0.09] ✱ |
| a person slowly waves with their left hand twice | left wrist above shoulder, right hand stays down | 100% | 100% | +0% [+0%, +0%] | 0.81 | 0.85 | -0.04 [-0.06, -0.02] ✱ |
| a man squats deeply three times while raising bot… | exactly 3 deep squats | 0% | 0% | +0% [+0%, +0%] | 0.81 | 0.86 | -0.05 [-0.07, -0.04] ✱ |
| a man takes one step back, sits down, then stands… | sits (pelvis < 65% of standing), ends standing | 10% | 8% | +3% [-11%, +17%] | 0.70 | 0.79 | -0.08 [-0.14, -0.04] ✱ |
| someone crawls across the floor then stands up. | on the floor (pelvis < 0.6 m), ends standing (> 0.85 m) | 17% | 68% | -51% [-70%, -31%] ✱ | 0.48 | 0.56 | -0.08 [-0.11, -0.04] ✱ |
| a person walks up stairs turns left and walks bac… | goes up ≥ 0.5 m and back down | 53% | 100% | -47% [-63%, -30%] ✱ | 0.78 | 0.84 | -0.05 [-0.07, -0.04] ✱ |
| a person walks like a zombie confused throughout … | arms raised to shoulder height > 50% of the time | 100% | 100% | +0% [+0%, +0%] | 0.64 | 0.65 | -0.01 [-0.03, +0.02] |
| a person swims freestyle. | body horizontal (> 60°) > 50% of the time | 100% | 100% | +0% [+0%, +0%] | 0.88 | 0.88 | +0.00 [-0.01, +0.01] |
| a person kicks with their right leg and then punc… | kicks with the right leg (right ankle rises > 0.4 m, more than the left) | 40% | 30% | +10% [-12%, +33%] | 0.61 | 0.62 | -0.02 [-0.06, +0.03] |
| a person jumps three times, then turns left and w… | exactly 3 jumps | 27% | 20% | +7% [-12%, +26%] | 0.57 | 0.52 | +0.05 [-0.02, +0.12] |
| a person does a cartwheel. | goes upside down (≥ 5 frames) | 100% | 100% | +0% [+0%, +0%] | 0.60 | 0.67 | -0.07 [-0.12, -0.03] ✱ |
| a person does a backflip. | goes upside down (≥ 5 frames) | 80% | 100% | -20% [-33%, -7%] ✱ | 0.53 | 0.61 | -0.08 [-0.15, -0.02] ✱ |
| a person runs forward and jumps over something, t… | (no check) | — | — | — | 0.72 | 0.72 | -0.00 [-0.03, +0.03] |
| a person is playing the violin. | (no check) | — | — | — | 0.74 | 0.85 | -0.11 [-0.16, -0.07] ✱ |
| a person walks slowly and sadly with their head d… | (no check) | — | — | — | 0.48 | 0.51 | -0.03 [-0.09, +0.02] |
| a person walks forward while juggling. | (no check) | — | — | — | 0.37 | 0.49 | -0.13 [-0.17, -0.08] ✱ |
| a person jogs in a figure eight. | (no check) | — | — | — | 0.62 | 0.66 | -0.03 [-0.07, +0.00] |
| all prompts | all checks pooled | 57% | 67% | -10% [-16%, -3%] ✱ | 0.66 | 0.70 | -0.05 [-0.07, -0.03] ✱ |

**Three groups of abilities:**
1. **Learned before 200k (fine at the proxy length):** left hand vs. right hand, zombie arms, swimming posture, going upside down for "cartwheel", jumping-jack arms. At or near 100% (90–100%) from ≤ 100k on.
2. **Learned between 200k and ~450k (the proxy can't show the endpoint):**
   - Counterclockwise circle: 37% at 175–225k → 100% from ~375k on.
   - Crawl, then stand up: 17% → 68% (arrives ~350k, noisy afterwards).
   - Up the stairs and back down: 53% → 100% from ~450k on.
   - Backflip goes upside down: 80% → 100%.
   - TMR sim of violin (0.74 → 0.85) and juggling (0.37 → 0.49).
3. **Never learned, at any checkpoint (training length doesn't help):**
   - Counting: exactly 3 squats 0–10%, exactly 3 jumps ~20%.
   - Sit down *and* stand up again within one prompt: ~10%.
   - Kick with the **right** leg: 30–50%, i.e. no better than picking a leg at random.

**Caveats.** With 10 samples per checkpoint a single checkpoint moves by ±15% by chance (e.g. jumping jacks swing 20–100% between neighbouring checkpoints after 500k; its "worse at the end" ✱ comes from the jump threshold, since the hands go up in every sample). That is why the table compares windows of several checkpoints. The checks are simple joint measurements: a pass means the measurable part of the prompt happened, not that the motion is good.

**Videos: the abilities that arrive after 200k** (columns 100k … 750k, 2 seeds; last column = end of training):

#### Counterclockwise circle: S-curves or clockwise until 300k, a closed counterclockwise loop from 400k
![[99 Attachments/meeting05/train_ccw.mp4]]

#### Crawl, then stand up: ends on the floor until 300k, standing from 400k
![[99 Attachments/meeting05/train_crawl.mp4]]

#### Stairs up and back down
![[99 Attachments/meeting05/train_stairs.mp4]]

#### Backflip
![[99 Attachments/meeting05/train_backflip.mp4]]

**For contrast, two abilities that never arrive:**

#### "Squats three times"
![[99 Attachments/meeting05/train_squat3.mp4]]

#### "Kicks with the right leg"
![[99 Attachments/meeting05/train_kickpunch.mp4]]

### What this means for the 200k proxy
- **Screening at 200k works for "does it learn faster".** Group 2 is exactly what a better recipe would show at 200k (e.g. CCW circle already at 100% at 200k instead of 37%). Group 3 failures show equally at 200k and 750k, so changes that target them (text encoder, E005) can be judged at 200k.
- **Risk: 200k rewards speed, not the endpoint.** A change that only converges faster would look like a win at 200k without being better at 400k+.
- **Proposal:** screen every Tier 1 change at 200k; confirm only the winner(s) at ~400k, where the qualitative checks and TMR plateau (FID keeps improving to 750k). Ask Simon, since he said not to train past 200k.

## 3. What this means for the plan
- **200k proxy:** see section 2. Screen at 200k, compare 200k runs only with each other (and with E003 at 200k), confirm winners at ~400k.
- **Text encoder (E005) looks more important than expected** (now tested, see section 4). Counting, left/right in a composed prompt and sit-then-stand fail at every checkpoint (section 2, group 3), so longer training doesn't fix them. MDM uses one pooled CLIP vector per prompt; per-word features (cross-attention) target exactly this.
- **The metrics miss these errors.** Proposal: keep these 18 prompts × 2 seeds as a fixed **qualitative check for every Tier 1 run** (≈ 1 min to sample and render), plus the cheap joint checks (turning direction, counts, left/right) as numbers.

## 4. Text encoder: CLIP → Qwen3-Embedding (E005)

Section 2 found abilities that **never** arrive with more training: counting, left/right in a composed prompt, sit-then-stand. MDM sees the prompt only as **one CLIP vector**. So first we tested whether that vector even contains the information, without any training. Then we ran one training run that changes only the vector.

### 4.1 Pre-training test: does the text vector even know "right" from "left"?

**Setup (no training, ~20 min).**
- **56 hand-written triples**: anchor, paraphrase, and a *contrast* that flips one concept. Example: "a person kicks with their **right** leg." / "someone does a kick using the right foot." / "a person kicks with their **left** leg."
- **Pass** if the anchor's vector is closer to the paraphrase than to the contrast. The contrast shares *more* words with the anchor, so an encoder that only matches words fails.
- Categories: left/right, counting, direction, speed, order (+ a body-part control).
- **Encoders compared:**
    - CLIP ViT-B/32 exactly as MDM uses it (first 20 tokens).
    - Qwen3-Embedding-0.6B.
    - Qwen3-Embedding-4B.
    - TMR's text encoder, as a reference: it was trained against motion, so it isn't a fair competitor.
- **Second test, closer to motion:** fit a linear map from each text vector to the (frozen) TMR motion embedding on the train split. Then retrieve the right motion among 32 on the test split. Details: `experiments/text_probe/RESULTS.md`.

![[99 Attachments/meeting05/probe_triples.png]]

| Pairs separated | CLIP (as in MDM) | Qwen3-Emb 0.6B | Qwen3-Emb 4B |
|---|---|---|---|
| left/right (10) | 0% | 0% | **80%** |
| counting (10) | 10% | 70% | **100%** |
| direction (10) | 20% | 30% | **90%** |
| speed (8) | 0% | 75% | **88%** |
| order / sequence (10) | 0% | 0% | 10% |
| **all except control** | **6%** | **33%** | **73%** |
| text→motion probe R@1 (test) | 0.58 | 0.68 | **0.72** |

**Takeaways**
- **CLIP as MDM uses it barely encodes what E003 gets wrong:** 0% left/right and 10% counting. That matches section 2: those failures come from the input, not from training length.
- **Size matters:** Qwen 0.6B fixes counting and speed but not left/right; 4B separates 73% of all pairs.
- **Order ("sit, then stand") fails for every single-vector encoder (≤ 10%).** Prediction: E005 will *not* fix sit-then-stand. That needs per-word features (cross-attention), a separate change.
- The Qwen vectors also carry more **motion-relevant** information: the text→motion probe gives R@1 0.58 → 0.72.
- Side finding: MDM cuts captions at 20 CLIP tokens, which truncates **16%** of HumanML3D captions; Qwen reads the full caption.

### 4.2 Experiment design (E005)

![[E005 experiment design.excalidraw]]

- **Only the 512 numbers per caption change.**
    - Qwen's 2560-D vector is compressed to 512-D (PCA fitted on training captions, keeping 95.8% of the variance and the probe's 73%).
    - It is scaled to CLIP's average length.
    - It goes into MDM's **unchanged** 512→512 text layer.
- **Why not all 2560 dimensions?** That needs a wider text layer. Under Adam a wider layer learns about 5× faster, which would mix "better text" with "faster learning". Kept as a follow-up.
- **Compared with E003 at the same steps.** Same seed, data order, starting weights and recipe. 200k steps (our proxy length) and the same evaluation queue. Embeddings are precomputed once, so training costs nothing extra.
- **Checked before launch (24/24):**
    - Feeding CLIP through the new code trains **bit-identically** to stock MDM.
    - Every caption is covered.
    - An E005 checkpoint can't be evaluated as a CLIP model by mistake.
- **Predictions written before the run:**
    - R@3 ↑, FID ≈.
    - Right-leg kick and counting checks ↑.
    - Sit-then-stand unchanged.
- **Decision rule written before the run:** keep Qwen if R@3 or the kick/counting checks improve beyond their 95% CI and FID isn't worse beyond its CI.
- Design: `docs/superpowers/specs/2026-12-03-e005-qwen-text-encoder-design.md`. Vault note: [[E005 - Qwen text encoder]].

### 4.3 Current result (3 Dec 12:15: E005 at 140k of 200k, evaluated up to 130k)

![[99 Attachments/meeting05/e005_vs_e003.png]]

Val split, EMA weights, CFG 2.5, 1000 motions × 3 reps:

| step | FID ↓ E003 → E005 | R@3 ↑ | MM-Dist ↓ | TMR sim ↑ | held-out loss |
|---|---|---|---|---|---|
| 40k | 2.02 → 1.97 | 0.648 → 0.680 | 4.04 → 3.82 | 0.29 → 0.36 | 0.0728 → 0.0728 |
| 60k | 1.08 → **0.86** | 0.711 → **0.744** | 3.59 → **3.31** | 0.35 → **0.42** | 0.0646 → 0.0641 |
| 80k | 0.98 → **0.70** | 0.729 → **0.778** | 3.47 → **3.13** | 0.38 → **0.46** | 0.0609 → 0.0605 |
| 100k | 0.77 → **0.62** | 0.745 → **0.793** | 3.34 → **3.03** | 0.40 → **0.48** | 0.0588 → 0.0582 |
| 130k | 0.72 → **0.54** | 0.755 → **0.802** | 3.27 → **2.95** | 0.43 → **0.50** | 0.0566 → 0.0560 |
| *E003 at 200k / 750k* | *0.655 / 0.490* | *0.776 / 0.798* | *3.105 / 3.033* | *0.451 / 0.488* | |

**Takeaways, per metric**
- **Slower start, then ahead:** E005 is behind on all four metrics until 20k, ahead on R@3 from 25k and on all four from 40k on.
- **R@3 (text match): better at every checkpoint from 25k on, about +5 points.** E005 reaches E003's *fully trained* 750k value (0.798) at ~110k steps.
- **MM-Dist (text–motion distance): about 0.3 lower throughout.** E005 at 100k equals E003 at 750k (3.03).
- **TMR sim (independent text–motion model): +0.07–0.08 throughout.** E005 at 110k (0.49) is at E003's 750k level.
- **FID (realism): 20–25% lower, which I did *not* predict** (expected "about equal"). E005 needs ~90k steps for E003's 200k FID (0.655), roughly half the steps. It isn't at E003's 750k FID (0.490) yet.
- **Raw weights and the APG sampler point the same way, with bigger margins:**
    - Raw weights at 130k: FID 0.61 → **0.32**, R@3 0.716 → 0.781.
    - APG at 100k: FID 0.60 → 0.44, R@3 0.767 → 0.822.
- **Held-out denoising loss is nearly the same** (0.0566 vs 0.0560). The model doesn't fit the data better; it gets a **more useful condition**, which shows up when sampling.

**Still open:**
- The 170k–200k window with confidence intervals (single checkpoints move about ±10% in FID).
- The 18-prompt checks (kick, counting, sit-then-stand), paired with E003. They run after training finishes (~16:15) and land in `experiments/text_encoder/RESULTS.md` tonight.
- Caveats: one seed per run; TMR and the benchmark evaluator share training data.

## Questions for Simon
- Is the left/right and counting failure known for MDM-type models, and does it count as an improvement target or is it out of scope?
- Is a fixed prompt set with simple joint checks a reasonable addition to FID / R-precision for deciding between runs?
- 200k screening + ~400k confirmation for the winner(s): acceptable, or strictly ≤ 200k?
- E005 (Qwen text vector) wins clearly at one seed. Enough to make it the new default for the next Tier 1 runs, or first a second seed / a 400k confirmation?
- Is a 4B embedding model OK as the text encoder? It is precomputed once, so it adds nothing at training or sampling time for dataset captions; new prompts need one Qwen forward pass.
- Next for text: all 2560 dimensions (wider text layer), or per-word features / cross-attention for order (sit, then stand), which no single vector encodes?

## Notes
Feedback from Simon (raw notes: [[00 Inbox/processed/meeting5-actual-meeting]]).

**Evaluation**
- Expand the deterministic joint checks (cheap to compute), run them regularly and use them as an eval to judge training. Add new checks when runs can't be told apart except by eye.
- Integrate the checks into training/eval, possibly replacing part of the current FID eval: checks every X steps, FID every Y steps (Y > X) to save compute.
- Watch clip length: are there enough frames for the motion (e.g. 3 jumps)? Take care when evaluating.
- After 200k: analyse how metric gains map to perceived quality (e.g. +10% TMR → how much better by eye). The final call is by eye, but metrics should guide.

**Data / captions**
- Bad captions mean we can't trust the model. Look at how HumanML3D captions were created and check a few examples by hand; decide whether re-captioning is needed.

**Text encoder**
- New encoder: judge whether it behaves similarly (to CLIP) apart from the intended gain.
- Qwen may help even more with longer / more detailed prompts (handles more text than CLIP).

**Compute**
- Compute is the bottleneck since we try many ideas: check GPU utilisation for bottlenecks and measure what % of training time goes to eval.

**Direction**
- Research + engineering style for now; can extend to new ideas: new conditioning (start frame, object, scene with physics), efficiency, autoregressive (ordering, long sequences), autoregressive diffusion, diffusion forcing (autoregressive for long, diffusion for short).

## Decisions
- Run E005 to 200k.
- Screening budget: promising runs go to ~400k, not-so-promising ones stop before 200k. Full-length training is reserved for later; 200k for now.

## Action items
- [ ] Finish E005 to 200k, then the metric-vs-perception analysis
- [ ] Integrate joint checks into training eval (checks every X steps, FID every Y); expand the check set
- [ ] Check clip lengths vs motions in the checks (enough frames?)
- [ ] Inspect HumanML3D caption creation + a few examples by hand → re-caption?
- [ ] Double-check Qwen: one embedding per text or per token (matters for cross-attention)
- [ ] Next text runs: full 2560-D; same approach with a linear projection instead of PCA
- [ ] Read up on MMDiT (multi-modality in one model)
- [ ] Later: other motion representations; newer transformer architectures from image diffusion (reuse layers/sizes); flow matching vs diffusion
- [ ] Profile GPU utilisation; measure % of training time spent on eval

---
*Reproduce section 2:* the same sampler with `--steps $(seq 25000 25000 750000) --seeds 0 1 2 3 4 5 6 7 8 9 --out save/E003_mdm50_baseline/vis_all` (≈ 30 min), then `experiments/visualize/analyze_checks.py --dir mdm_assets/save/E003_mdm50_baseline/vis_all --plot <png>`; checks in `experiments/visualize/checks.py`.

*Reproduce section 1:* `cd baselines/mdm && .venv/bin/python ../../experiments/visualize/sample_checkpoints.py --run save/E003_mdm50_baseline --steps 25000 50000 100000 200000 400000 600000 750000 --out save/E003_mdm50_baseline/vis_meeting05`, then `experiments/visualize/render_grid.py` (prompts: `experiments/visualize/prompts.json`). Videos: `vault/99 Attachments/meeting05/`.
