"""Segment a worn garment through a whole video with SAM 2 (replaces the interactive muggled_sam step).

Writes one PNG per video frame into --out_dir (alpha = garment), the format that
DatasetGeneration/upperbody_dataset_generation.py --mask_dir expects.

Example (brown hoodie, prompts in fractions of frame width/height on --prompt_frame):
  python tools/segment_garment.py --video IMG_5029.MOV --out_dir ./masks/brown_hoodie --preview masks_check.mp4 \
      --pos "0.53,0.30 0.53,0.42 0.30,0.38 0.76,0.38" --neg "0.54,0.15 0.21,0.50 0.79,0.50 0.53,0.60"
"""
import argparse
import os
import sys
import shutil
import tempfile

import cv2
import numpy as np
import torch
from sam2.sam2_video_predictor import SAM2VideoPredictor


def parse_points(s, w, h):
    return [(float(x) * w, float(y) * h) for x, y in (p.split(',') for p in s.split())] if s else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--pos', required=True, help='garment points "x,y x,y ..." as fractions of the frame')
    ap.add_argument('--neg', default='', help='non-garment points (face, hands, pants)')
    ap.add_argument('--prompt_frame', type=int, default=0)
    ap.add_argument('--height', type=int, default=1024, help='segmentation resolution; masks are upscaled later')
    ap.add_argument('--chunk', type=int, default=300, help='frames per SAM 2 pass, bounds RAM use')
    ap.add_argument('--model', default='facebook/sam2.1-hiera-large')
    ap.add_argument('--preview', default='', help='optional mp4 with the mask drawn over the video')
    opt = ap.parse_args()

    os.makedirs(opt.out_dir, exist_ok=True)
    frames_dir = tempfile.mkdtemp(prefix='sam2_frames_')
    cap = cv2.VideoCapture(opt.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        size = (round(w * opt.height / h), opt.height)
        cv2.imwrite(os.path.join(frames_dir, f'{n:05d}.jpg'), cv2.resize(f, size, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
    cap.release()
    assert n > opt.prompt_frame, f'video has {n} frames'
    W, H = size
    print(f'{n} frames at {W}x{H}, {fps:.1f} fps')

    predictor = SAM2VideoPredictor.from_pretrained(opt.model)
    pts = parse_points(opt.pos, W, H) + parse_points(opt.neg, W, H)
    labels = [1] * len(parse_points(opt.pos, W, H)) + [0] * len(parse_points(opt.neg, W, H))
    masks = [None] * n

    def run(start, end, step, prompt):
        """Propagate from local frame 0 (= `start`) over frames start..end (step +1 or -1)."""
        idx = list(range(start, end, step))
        chunk_dir = tempfile.mkdtemp(prefix='sam2_chunk_', dir=frames_dir)
        for j, i in enumerate(idx):  # SAM 2 reads frames by numeric name, so relink in propagation order
            os.symlink(os.path.join(frames_dir, f'{i:05d}.jpg'), os.path.join(chunk_dir, f'{j:05d}.jpg'))
        state = predictor.init_state(video_path=chunk_dir, offload_video_to_cpu=True)
        if isinstance(prompt, np.ndarray):
            predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=prompt)
        else:
            predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, points=np.array(pts, np.float32),
                                            labels=np.array(labels, np.int32))
        for j, _, logits in predictor.propagate_in_video(state):
            masks[idx[j]] = (logits[0, 0] > 0).cpu().numpy()
        predictor.reset_state(state)

    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        # forward from the prompt frame to the end, then backward to frame 0, in overlapping chunks;
        # each chunk starts from the previous chunk's last mask
        for step, stop in ((1, n), (-1, -1)):
            s, prompt = opt.prompt_frame, None
            while s != stop - step:
                e = s + step * opt.chunk
                e = min(e, n) if step > 0 else max(e, -1)
                run(s, e, step, prompt)
                print(f'frames {s}..{e - step} done')
                s, prompt = e - step, masks[e - step]

    assert all(m is not None for m in masks), 'some frames got no mask'
    empty = [i for i, m in enumerate(masks) if m.sum() == 0]
    if empty:
        print(f'WARNING: {len(empty)} frames have an empty mask, e.g. {empty[:10]}', file=sys.stderr)

    out = None
    for i, m in enumerate(masks):
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[..., 3] = m * 255
        cv2.imwrite(os.path.join(opt.out_dir, f'{i:05d}.png'), rgba)
        if opt.preview:
            f = cv2.imread(os.path.join(frames_dir, f'{i:05d}.jpg'))
            f[m] = (0.5 * f[m] + [0, 0, 127]).astype(np.uint8)
            out = out or cv2.VideoWriter(opt.preview, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
            out.write(f)
    if out:
        out.release()
    shutil.rmtree(frames_dir)
    print(f'wrote {n} masks to {opt.out_dir}')


if __name__ == '__main__':
    main()
