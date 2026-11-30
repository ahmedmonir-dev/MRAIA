---
title: Findings log
summary: What we have learned from the code, papers and experiments, including why the output looks like a filter and the fixes sorted by effort. New findings are appended at the end.
---

# Findings

## From the repo walk-through (Nov 2026)

- **BodyMap vs per-garment network.** BodyMap is one per person (the recording model), maps VM + Sapiens heatmaps to
  a clean body map, and is used only while building the garment dataset. The per-garment network (ReGarSyn) maps
  VM + body map to garment + mask and runs in the mirror. BodyMap is not used at run time: it knows one person,
  DensePose is more exact on tight clothes, and Sapiens + BodyMap would cost FPS.
- The BodyMap training video and the garment videos must use the same person with similar movements.
- The repo's dataset script is the old method only (VM from BEV, SDP from DensePose, no BodyMap). Using it on loose
  garments reproduces the broken-map mismatch.
- RTV's full method is only partly reproducible from public code: `demo.py` only runs two released full-body
  checkpoints. Rebuilding the training pipeline is a necessary first step.
- Training on systematically broken inputs does not make clean inputs easier: the network learns shortcuts from the
  errors (like errors-in-variables bias in regression). Train on the kind of input the mirror will see.

## Why the output looks like a "filter" (compositing)

- Hard 0/1 mask (`alpha > 128`) eroded by 1 px; the mask edge flips frame to frame (shimmer).
- Studio lighting baked into the garment, no adaptation to the store.
- The customer's own clothes are not removed and peek out.
- Nothing keeps hands in front of the garment; stretched arms can leave the crop.
- Dark rim from black-background JPEG training garments (why the erode exists).
- Warps and compositing run on the CPU at full frame size.

## Fixes sorted by effort

**Quick wins:** soft alpha in compositing; train on straight colour (fill edge pixels with garment colour), save
garments as PNG, add a mask loss; hands and head back on top; smooth alpha over time; crop smoothing for the upper
body; hold the last good garment for a few frames when BEV or DensePose fails; warps and compositing on the GPU;
separate frame-grabber thread; fp16 / TensorRT; parallel stages; fix the label resize and the VGG offset.

**Moderate:** recurrent upper-body model (clip loader + training script); lighting harmonisation (match garment
brightness and colour to the customer region, statistics first); mirror zone + tracking + one shared person choice;
fine-tune from an existing checkpoint; a recording protocol with rare poses.

**Research:** clothing-robust body input at run time; shared backbone with per-garment parts; removing the
customer's own clothes (inpainting), a stretch goal.

## Log

<!-- record_finding appends dated entries below this line -->

### 2026-11-21 · Half precision (--fp16 on) does not change garment quality: on the brown hoodie generator (epoch-16 snapshot), fp16 vs fp32 output differs by at most 1.00/255 on any pixel and 0.016/255 on average ove [truncated]
- Evidence: 8 training-set inputs (frames 0, 250, 500, 645, 900, 1049, 1300, 1614 of PerGarmentDatasets/brown_hoodie), checkpoints/brown_hoodie_e16. Measured on CPU with fp16 simulated (weights and every layer output rounded to fp16) because the GPU was full from training; real GPU fp16 (cuDNN, fp32 accumulation) expected to be similar but not measured. Confirms the comment at VITON/frame_processor.py:229.
- Tags: fp16, quality, inference, brown_hoodie

### 2026-11-21 · LiveVVT (arXiv 2608.26714) facts from the paper: 1.3B Wan2.1-Fun student distilled (DMD-based "CoMD") from a 14B teacher; 512x384; 22.39 FPS sustained but 1.56 s first-chunk latency and chunk-based ou [truncated]
- Evidence: https://arxiv.org/abs/2608.26714 and HTML v2 (first ~40% read verbatim; remainder via extracted summary). Eq. 1 conditioning c_t = (m_t, p_t, x̄_t).
- Tags: literature, LiveVVT, correction

### 2026-11-29 · The body map given to the upper-body network is constant (255 in all three channels) on the torso and legs, so it carries no surface coordinates there; the back print's position can only come from the [truncated]
- Evidence: util/densepose_util.py:114 (result[torsoleg_mask] = 255 writes all channels); measured on frame 560: SDP torso values are only 255, raw IUV has 221 distinct U values. The network's DensePose input keeps coordinates on the arms, hands and head. A neural-texture prototype uses the raw IUV (model/neural_texture).
- Tags: print, sdp, neural texture

### 2026-11-29 · In the hands-on-hips back view, the trousers showing through the hoodie come from DensePose labelling trousers next to the hand as 'hand', which the pipeline keeps in front
- Evidence: example_input.mp4 frames 180 and 190: label-4 pixels under the garment have median BGR (33,28,25) / (31,25,24), the trousers' colour; the other hand (label 3) is (75,81,92) / (78,84,97). --keep_in_front none removes the holes, --alpha_gate 0 does not. Fix behind --clean_hands (composition/scene_fit.py), visually checked on 4 frames; flicker added 1.40 to 1.37.
- Tags: compositing, densepose, occlusion

### 2026-11-30 · Only brown_hoodie and the authors' pink blouse can be retrained without filming; other garments have networks and photos only
- Evidence: 2026-11-29 search of this PC and the authors' Hugging Face pages (not exhaustive). jin_18: one photo plus rtv_ckpts weights, no recording found. coat.zip (wuzaiqiang/DataTransfer): 6348 cut-out frames, person removed in the 2 frames opened, cse features, so VM/SDP inputs cannot be rebuilt; the repo has no full-body training code. Imitating jin_18 looks feasible: on 12 hoodie poses it painted a clean front bow and plain back (viewed only, not trained). Licences: rtv_ckpts Apache-2.0, Per-GarmentDataset CC BY-NC 4.0 (pink blouse: no commercial use).
- Tags: data, jin_18, coat, licence

### 2026-11-30 · Pink blouse dataset built from the authors' example video: 2136 frames, no gaps, alignment checks passed
- Evidence: PerGarmentDatasets/pink_blouse (4.1 GB) from RTV/test_data/example_video.mp4 and masks.tar, extracted to masks/pink_blouse. Torso/arm labels inside the mask 97% on average, lowest 86% (30 frames); no mask-area jump over 15%; alignment viewed on 10 frames. Held-out blocks by the hoodie's rule (54 frames centred at 10/30/50/70/90%): 187:241,614:668,1041:1095,1468:1522,1895:1949, set before any result. No print on this garment, so it cannot test prints; eval_heldout print_lpips is meaningless on it.
- Tags: data, pink_blouse

### 2026-11-30 · Live mirror sessions ran without errors, but there is no picture or user verdict yet, so live quality is unknown
- Evidence: 2026-11-29 evening: hoodie B/A/brown_hoodie with --clean_hands --light_match 0.5 --hide_long_top (first live use of the flags). 2026-11-30 12:05 to 12:08: pink_B, hoodie B/A, jin_18, flags off. Both exit 0 over DroidCam 1280x720; no frames saved, live fps not measured. 'No person detected' printed 1688 and 1962 times, cause unknown.
- Tags: live, mirror

### 2026-11-30 · Scene-fit flags: limits of the measurements behind --light_match and --hide_long_top
- Evidence: light_match 0.5: garment colour error falls 22-38% under artificial casts, only 4% with no cast (15 held-out frames); flicker 1.40 to 1.16 is largely the garment getting about 10% darker, not stability. hide_long_top: synthetic clips only, thresholds adjusted on the same set (135.9 to 4.4 plain shirt); the hide-only benchmark in results/step2 predates the rewrite, ignore it. All flags on: 19.1 fps (one run) vs 19.8 and 20.2 off, composite p50 5.5 vs 3.3 ms. All off by default.
- Tags: compositing, light_match, hide_long_top
