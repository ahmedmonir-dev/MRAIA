---
title: Suggested modifications (for team review)
summary: Alternatives or additions to the proposal that Claude or teammates have suggested, with reasoning and evidence. The team reviews and accepts or rejects them.
---

# Suggested modifications

Each entry: what is suggested, what it would replace or add to, why it could be better, evidence, and effort.
Accepted suggestions move into `proposals` and get a line in `decisions`.

## Log

<!-- suggest_modification appends dated entries below this line -->

### 2026-11-21 · Neural-texture M5: shared renderer + per-garment texture in DensePose UV space
- Relation to the proposal: alternative to M5 (keeps its goal, replaces FiLM code + per-garment decoder)
- Why it could be better: Today the network gets DensePose UV coordinates drawn as a colour image (util/densepose_util.py:62-71, VITON/frame_processor.py:465-468) and must memorise the whole garment texture, logo included, in its conv weights, indexed by those colours. That is a likely reason prints come out blurry (brown hoodie e40: back logo still unreadable). Instead, give each garment a learnable neural texture (e.g. 16 channels per DensePose part, sampled per pixel with the IUV the pipeline already computes) and let one shared U-Net render garment RGBA from the sampled texture + VM. Fine detail then lives in a texture map aligned to the body surface, a lookup instead of memorisation. It also does what M5 wants: the shared renderer learns bodies/poses from every garment; a new garment = a new texture (tens of MB) trained with the renderer frozen or lightly tuned. The per-garment part has its capacity where the detail is, unlike a 6-9M decoder that must hold the print.
- Evidence: Established pattern for video-trained person/garment rendering: Deferred Neural Rendering (Thies et al. 2019), Textured Neural Avatars (Shysheya et al. CVPR 2019, DensePose-style UV + learned texture, real time), StylePeople (Grigorev et al. CVPR 2021), ANR (Raj et al. CVPR 2021). The data already exists: the dataset script saves per-frame IUV (DatasetGeneration/upperbody_dataset_generation.py:118), so a prototype trains on PerGarmentDatasets/brown_hoodie directly and compares against the pix2pixHD baseline (EXP-002). Novelty for per-garment try-on with a shared renderer not yet checked.
- Effort and hardware: Prototype on one garment: about 1-2 weeks of code (texture sampler, small U-Net, loader reusing *_iuv.npy) and per-garment training on the 4080 (time unmeasured; expected well under the 12.5 h pix2pixHD run since the renderer is smaller). Shared renderer over many garments needs multi-garment data (own recordings, or ViViD videos with DensePose, licence permitting) and the cloud GPU.
- Risks: Loose parts outside the body surface (hood, baggy hem, sleeves beyond the wrist) have no body UV; the renderer must paint them from nearby texture, which can smear. DensePose UV jitter moves the texture (needs the existing smoothing / temporal filter). Gains over pix2pixHD are a hypothesis until the one-garment prototype is measured (garment-region LPIPS, logo-crop LPIPS, warping error, FPS on held-out frames).
- Status: awaiting team review

### 2026-11-21 · Real-time harmonisation layer trained self-supervised on our own recordings
- Relation to the proposal: new; targets the "filter" look, which M1-M5 do not address
- Why it could be better: The filter look comes mostly from compositing: the garment keeps the recording room's lighting and does not take the store's light, shadows or the camera's colour response (findings: "Why the output looks like a filter"). A small image-harmonisation network (a few M weights, a few ms) after the compositor fixes this: input camera frame + RTV garment layer + alpha, output a relit composite. Training pairs are free: in each garment recording the real frame is ground truth; build the input by replacing the garment region with the RTV prediction and random colour/brightness/white-balance shifts, and train the network to recover the real frame (standard self-supervised harmonisation recipe). Step 0 is the statistics-based harmonisation already listed as a moderate fix, as the baseline it must beat.
- Evidence: Fast harmonisation networks exist and run at video rate on HD frames, e.g. Harmonizer (Ke et al. ECCV 2022, regresses global filter parameters, video capable) and PCT-Net (Guerreiro et al. CVPR 2023). Our recordings already give paired real frames and garment masks (PerGarmentDatasets/*).
- Effort and hardware: Small to moderate: training on the 4080 is feasible (small network, 512 crops). Evaluation needs a store-like test recording with different lighting from the garment recording.
- Risks: Trained on lighting perturbations of one room, it may not generalise to real store light; it must not change garment colour beyond what the light explains (customers judge the colour). Adds a few ms per frame.
- Status: awaiting team review

### 2026-11-28 · Move lighting match and own-collar removal ahead of further retraining
- Relation to the proposal: new; changes order of anti-filter rounds; overlaps the 2026-11-21 harmonisation suggestion
- Why it could be better: Remaining visible problems seem to be reddish tint, flat lighting and the customer's own collar showing. Mask L1 and LPIPS do not directly target these.
- Evidence: Three frames of test_brown_hoodie_e160.mp4 viewed by Claude, a visual impression only.
- Risks: Small sample, one test video whose person and room differ from the recording; priorities may change once A and B are compared.
- Status: awaiting team review

### 2026-11-28 · --bg_plate: replace own clothing outside the garment and body with an empty-scene photo
- Relation to the proposal: new; idea from the user's anti-filter brief, complements --cover_worn
- Why it could be better: cover_worn can only grow the garment a short way. A plate captured at start-up could hide loose clothing that sticks out further.
- Evidence: composition/garment_fit.py docstring: a much larger or longer top still shows. Not implemented or measured.
- Risks: Needs a fixed camera and stable exposure; moving people and shadows break the plate.
- Status: awaiting team review

### 2026-11-28 · Record a second hoodie video with missing poses, and a lighter garment for rim tests
- Relation to the proposal: new; data and evaluation for anti-filter work
- Why it could be better: A second recording gives an independent test and covers the poses EXP-001/002 notes list as missing. A lighter garment would reveal dark rims that a near-black hoodie hides.
- Evidence: EXP-002 notes (missing poses, dark patches at hands on hips); garment recording IMG_5029.MOV is a 31 s single pass.
- Effort and hardware: Recording plus SAM 2 masks and dataset generation; a lighter garment also needs its own training run.
- Status: awaiting team review

### 2026-11-29 · --hide_long_top: continue the trousers over a long own top below the hem, instead of stretching the garment to it
- Relation to the proposal: new; addresses the customer's own clothing below the hem, which cover_worn excludes
- Why it could be better: Stretching the garment's hem to the customer's hem would misrepresent the product's length and distort its details. Painting the trousers over the exposed cloth keeps the true length and leaves everything alone when unsure.
- Evidence: Synthetic test only (long white top painted on 30 frames of example_input.mp4, the original frame as truth): band error 135.9 to 4.4 for a plain shirt, 112.6 to 4.6 with folds; patterned, same-coloured and ankle-length cases unchanged or nearly (0, 0 and 38 px changed). Thresholds were adjusted on this same synthetic set. No real long-top clip exists yet.
- Effort and hardware: Implemented, off by default, no training. Composite p50 3.3 ms (all off) to 5.5 ms with all three flags on.
- Risks: Plain tops only; a wrong cloth mask would paint over real trousers. Needs real clips (RECORDING_CHECKLIST.md) before any default changes. A loose top also corrupts DensePose, which this does not fix.
- Status: awaiting team review
