Expand the checks (cheap to compute) -> run regularly, take as eval to judge training -> extend when not distinguishable (only by eyes)
Promising run runs to 400k, not so promising stop before 200k 
Encoding: judge if new encoder behaves similarly
Enough frames to do the jumps/motions or not -> tAKE CARE WHEN EVAL
Caption & dataset: (1) bad capture -> can not trust the model -> look at how the caption be created, look at some examples by hand (see a few by hand) -> see if we need to recapture

Run 005 until 200k
Deterministic checks are cheaper so integrate it into the training and eval (maybe replace current FID stuffs). Our deterministic checks run every X steps, then FID every Y steps to save compute


QWEN may be even better for more detailed prompts -> can handle more texts in comparison

Next experiments:
- 2560-D full + Same approach but use linear instead of PCA
- Double check QWEN if we have one embedding for the whole text or for each token Cross attention (important)
- Look into MMDiT (multi modality handling in one model)


- Try different motion representations
- Try diff architecture: instead of MDM newer transformers, could come from image diffusion, reuse their architecture/number of layers
- try flow vs diffusion

Reserve full training later, for now 200k

Check GPU util to find bottlenecks (not training)

Look at the research + engineering style for now but could be extended to new ideas: new conditioning (start frame, object, scene with physics) + efficiency + autoregressive (good for ordering and long sequence) + autogressive diffusion + diffusion forcing
(autogressive for long, diffusion for short)

After 200k
: get the analysis: 10% TMR leads to how much % in perception
ultimately we decide using eyes but good to have metrics to guide

ALWAYS: trying out ideas a lot  of the time -> compute is bottleneck very important -> check again if how much % training time spent on eval