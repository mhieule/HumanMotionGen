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
2. What this means for the Tier 1 plan
3. *(add: E-eval result, first Tier 1 run)*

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
  - **Second half of long sequences.** "Runs, jumps over something, **then turns around** and jumps back": the GT turns ~200°; the 600k/750k samples turn ≤ 60°. Yet TMR sim *rises* (0.65 → 0.75).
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
Turning while moving: GT +202°. 200k +253° / +47°, 600k +10° / +25°, 750k +1° / −58°. The turn-around is mostly missing at 600k/750k (check by eye: a turn on the spot doesn't count in this measure).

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

## 2. What this means for the plan
- **200k proxy:** it misses some abilities the model only gets later (path direction, getting up from the floor). Compare 200k runs with each other, not with the final baseline.
- **Text encoder (E005) looks more important than expected.** Counting, left/right in a composed prompt and the second half of a sequence fail at every checkpoint, so longer training doesn't fix them. MDM uses one pooled CLIP vector per prompt; per-word features (cross-attention) target exactly this.
- **The metrics miss these errors.** Proposal: keep these 18 prompts × 2 seeds as a fixed **qualitative check for every Tier 1 run** (≈ 1 min to sample and render), plus the cheap joint checks (turning direction, counts, left/right) as numbers.

## Questions for Simon
- Is the left/right and counting failure known for MDM-type models, and does it count as an improvement target or is it out of scope?
- Is a fixed prompt set with simple joint checks a reasonable addition to FID / R-precision for deciding between runs?

## Notes

## Decisions

## Action items
- [ ]

---
*Reproduce:* `cd baselines/mdm && .venv/bin/python ../../experiments/visualize/sample_checkpoints.py --run save/E003_mdm50_baseline --steps 25000 50000 100000 200000 400000 600000 750000 --out save/E003_mdm50_baseline/vis_meeting05`, then `experiments/visualize/render_grid.py` (prompts: `experiments/visualize/prompts.json`). Videos: `vault/99 Attachments/meeting05/`.
