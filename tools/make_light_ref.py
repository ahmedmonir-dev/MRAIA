"""Measure the light of a garment's recording, for --light_match. Uses the training frames only.

    python tools/make_light_ref.py --video IMG_5029.MOV --dataset_path PerGarmentDatasets/brown_hoodie \
        --out rtv_ckpts/hoodie_B_vmsdp2ta/light_ref.json
"""
import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
import cv2
import numpy as np
import torch
from composition.garment_fit import _dilate
from composition.scene_fit import light_statistic
from eval_heldout import RANGES  # same folder; "tools" also names an installed package

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--video', required=True)
ap.add_argument('--dataset_path', required=True)
ap.add_argument('--out', nargs='+', required=True)
ap.add_argument('--holdout_ranges', default=RANGES)
args = ap.parse_args()
held = [tuple(int(v) for v in r.split(':')) for r in args.holdout_ranges.split(',') if r]
cap, stats, i = cv2.VideoCapture(args.video), [], -1
while True:
    ok = cap.grab()
    i += 1
    if not ok:
        break
    if i % 45 or any(a <= i < b for a, b in held):
        continue
    iuv = os.path.join(args.dataset_path, '%05d_iuv.npy' % i)
    ok, frame = cap.retrieve()
    if not ok or not os.path.exists(iuv):
        continue
    label = torch.from_numpy(np.load(iuv)[..., 0].astype(np.uint8)).cuda()
    frame = cv2.resize(frame, (label.shape[1], label.shape[0]), interpolation=cv2.INTER_AREA)
    stats.append(light_statistic(torch.from_numpy(frame).cuda(), ~_dilate(label > 0, 12)).cpu().numpy())
assert len(stats) >= 10, 'only %d usable frames: wrong video or dataset?' % len(stats)
ref = [float(v) for v in np.median(stats, 0)]
print(len(stats), 'frames; bgr linear', ref, 'spread', np.std(stats, 0))
for out in args.out:
    with open(out, 'w') as f:
        json.dump({'bgr_linear': ref, 'frames': len(stats)}, f)
