---
tags: [meeting]
date: 
course: Practical Course
with: Simon Giebenhain
---
# Meeting 05: summary

> [!summary] TL;DR
> 1. **The E003 baseline has three kinds of abilities:** learned before 200k, learned between 200k and ~450k, and **never learned at any checkpoint** (counting, left/right in a composed prompt, sit-then-stand).
> 2. **The "never learned" ones point to the text vector:** CLIP, as MDM uses it, separates only **6%** of caption pairs that differ in one concept. Qwen3-Embedding-4B separates **73%**, with no training needed to see it.
> 3. **E005 swaps only the text vector (CLIP → Qwen):** after a slightly slower start (behind until 20k), it is **better on all four metrics at every checkpoint from 40k on**: 
> 	1. R@3 +5 pts
> 	2. FID −25%, 
> 	3. and at E003's *fully trained* (750k) level on R@3, MM-Dist and TMR. 

Full details: [[Meeting 05]] · [[E003 - MDM-50 baseline training run]] · [[E005 - Qwen text encoder]]

---

## 1. Qualitative review of the E003 checkpoints

**Setup:** 18 hard prompts (direction, counting, left/right, sequences, rare actions) × 10 seeds × all 30 checkpoints (25k … 750k). Same noise per seed at every checkpoint. Automatic pass/fail check on the joints per prompt (e.g. "turns ≥ 180° counterclockwise", "the *right* ankle rises").

- checks
|Prompt|Rule|
|---|---|
|counterclockwise circle|walking direction turns ≥ 180° counterclockwise|
|squats three times|exactly 3 dips of the pelvis height|
|jumps three times|exactly 3 peaks of the lower foot's height|
|kick with the right leg|right ankle rises > 0.4 m, and more than the left ankle|
|wave with the left hand|left wrist above the shoulder, right hand stays down|
|sit down, then stand up|pelvis drops below 65% of standing height, ends standing|
|crawl, then stand up|pelvis below 0.6 m at some point, ends above 0.85 m|
|stairs up and back down|rises ≥ 0.5 m and comes back down|
|cartwheel / backflip|head below the pelvis for ≥ 5 frames|
|zombie / swim / jumping jack|arms at shoulder height > 50% of the time / torso tilted > 60° > 50% of the time / jumps with both hands above the head|

![[99 Attachments/meeting05/checks_over_training.png]]

| Group                    | Examples (pass rate around 200k → end of training)                                                               | Meaning                                        |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| **Learned before 200k**  | left-hand wave 100%, zombie arms, swim posture, cartwheel goes upside down                                       | fine at the proxy length                       |
| **Learned 200k → ~450k** | CCW circle 37% → 100%, crawl then stand 17% → 68%, stairs up/down 53% → 100%                                     | the 200k proxy not final yet?                  |
| **Never learned**        | exactly 3 squats 0%, exactly 3 jumps ~20–27%, sit then stand ~10%, kick with the **right** leg 30–40% (= chance) | **training length doesn't help → text input?** |

![[99 Attachments/meeting05/train_kickpunch.mp4]]
*"Kicks with the right leg" at 100k … 750k: only 30–40% of samples kick high with the right leg, at every checkpoint (skeleton: left = blue, right = red).*

**Takeaways**
- **The 200k proxy works for screening** changes that target the "never learned" group, and for speed. Proposal: confirm only the winner at ~400k, where the checks and TMR plateau.
- **FID / R-precision miss these errors** (CCW circle walked clockwise still scores TMR 0.72). We keep the 18 prompts + joint checks as a fixed qualitative test for every run.

---

## 2. Experiment: text encoder with Qwen (E005)

### 2.1 Pre-experiment (no training): does the text vector know "right" from "left"?

**Setup:** 56 minimal pairs/triplets. Example: anchor "a person kicks with their **right** leg." vs paraphrase "someone does a kick using the right foot." vs contrast "… their **left** leg". **Pass** = the anchor's vector is closer to the paraphrase than to the contrast. 

Compared: CLIP, Qwen3-Embedding-0.6B and 4B. 
Second test: linear map text → motion embedding, retrieval R@1 on test.

![[99 Attachments/meeting05/probe_triples.png]]

**Takeaways**
- **CLIP (as MDM uses it): 6% overall; left/right 0%, counting 10%.** The information E003 never learns is mostly *not in its input*.
- **Qwen 4B: 73%** (0.6B: 33%). Bigger helps: left/right goes 0% → 80% only at 4B.
- **Order ("sit, then stand") fails for every single-vector encoder (≤ 10%)**, so we expect E005 *not* to fix it.
- Also: MDM truncates 16% of captions at 20 CLIP tokens.

### 2.2 Experiment design

![[E005 experiment design.excalidraw]]

- **One change only:** Qwen's 2560-D vector → PCA to 512 (keeps 95.8% of the variance) → scaled to CLIP's length → MDM's unchanged text layer. Everything else is identical to E003: seed, data order, starting weights, recipe, 200k steps, evaluation.
- **Why compress, not use all 2560 dims?** A wider layer learns ~5× faster under Adam, which would mix "better text" with "faster learning". Full size is the follow-up.
- **Verified before launch:** with CLIP fed through the new code, training is **bit-identical** to stock MDM.

### 2.3 Current result (E005 at 140k of 200k; evaluated up to 130k)

![[99 Attachments/meeting05/e005_vs_e003.png]]

| | FID ↓ | R@3 ↑ | MM-Dist ↓ | TMR sim ↑ |
|---|---|---|---|---|
| E003 (CLIP) at 130k | 0.717 | 0.755 | 3.27 | 0.43 |
| **E005 (Qwen) at 130k** | **0.536** | **0.802** | **2.95** | **0.50** |
| *E003 at 200k (proxy end)* | *0.655* | *0.776* | *3.11* | *0.45* |
| *E003 at 750k (fully trained)* | *0.490* | *0.798* | *3.03* | *0.49* |

**Takeaways**
- **Slower start, then ahead:** behind on all four metrics until 20k, ahead on all four from 40k on.
- **Text following: clearly better (R@3 from 25k on).** E005 hits E003's **750k** R@3, MM-Dist and TMR at ~100–110k steps.
- **Realism: FID 20–25% lower, which we did *not* predict.** E005 reaches E003's 200k FID at ~90k steps. Raw weights show the same with bigger margins (130k: 0.61 → 0.32).
- **Held-out loss is almost identical:** the model doesn't fit better; it gets a **more useful condition**.
- **Open until tonight:** the 170–200k window with CIs, and the prompt checks (kick, counting, sit-then-stand). Caveat: one seed per run.

---

## 3. Next steps & questions

**Proposed next steps**
1. Finish E005 (tonight) → if the window and checks confirm, **Qwen becomes the text vector for all next Tier 1 runs**.
2. Follow-ups on text:
    - (a) all 2560 dims with a wider text layer;
    - (b) per-word features / cross-attention & MMDit for *order* (sit, then stand), which no single vector encodes.
3. Keep the 18 prompts + joint checks as a standard report for every run.

**Questions**
- 200k screening + ~400k confirmation for the winner: OK, or strictly ≤ 200k?
- Next for text: full 2560-D, or per-word cross-attention?

## Feedback
Simon's feedback, decisions and action items: [[Meeting 05#Notes]].
