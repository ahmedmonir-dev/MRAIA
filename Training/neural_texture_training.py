"""Train the neural-texture prototype on one garment. Same frames, crops, augmentation, seed and split as hoodie A/B.

    python -u Training/neural_texture_training.py --dataset_path ./PerGarmentDatasets/brown_hoodie --name hoodie_NT \
        --holdout_ranges 159:213,530:584,902:956,1273:1327,1645:1699 --epochs 100
"""
import argparse
import os
import random
import sys
import time

sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F

from Datasets.upperbody_garment import upperbody_garment as base
from model.neural_texture import NeuralTextureNet


class NeuralTextureDataset(base.UpperBodyGarment):
    """As UpperBodyGarment, with the full DensePose IUV (its simplified map erases the torso's coordinates)."""

    def __getitem__(self, index):
        self._trans = None
        rec = self.randomaffine

        def remember(t):
            self._trans = rec(t)
            return self._trans
        self.randomaffine = remember
        try:
            garment, vm, _, mask = super().__getitem__(index)
        finally:
            self.randomaffine = rec
        name = os.path.basename(self.image_list[index]).split('_')[0]
        iuv = np.load(os.path.join(self.img_dir, name + '_iuv.npy')).astype(np.uint8)
        iuv = cv2.resize(iuv, (self.raw_width, self.raw_height), interpolation=cv2.INTER_NEAREST)
        # nearest: a blend of two part labels would be a third part. Straight to 512, the affine scaled by half
        iuv = cv2.warpAffine(iuv, np.float64([[0.5], [0.5]]) * self._trans, (512, 512), flags=cv2.INTER_NEAREST)
        t = torch.from_numpy(iuv).to(garment.device)
        return garment, vm, mask, t[..., 0].long(), t[..., 1:].permute(2, 0, 1).float() / 255.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset_path', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--holdout_ranges', default='')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--max_frames', type=int, default=0, help='smoke test: use only this many frames')
    args = ap.parse_args()
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    ds = NeuralTextureDataset(args.dataset_path, holdout_ranges=args.holdout_ranges)
    if args.max_frames:
        step = max(len(ds.image_list) // args.max_frames, 1)
        ds.image_list = ds.image_list[::step][:args.max_frames]
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True)
    net = NeuralTextureNet().cuda()
    perc = lpips.LPIPS(net='vgg', verbose=False).cuda().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.5, 0.999))
    out_dir = os.path.join('checkpoints', args.name)
    os.makedirs(out_dir, exist_ok=True)
    print('%d frames, %.1f M weights' % (len(ds), sum(p.numel() for p in net.parameters()) / 1e6))
    for epoch in range(1, args.epochs + 1):
        for g in opt.param_groups:       # constant for the first half, then down to zero, as in A and B
            g['lr'] = args.lr * min(1.0, 2.0 * (args.epochs - epoch + 1) / (args.epochs + 1))
        t0, tot = time.time(), np.zeros(3)
        for garment, vm, mask, part, uv in loader:
            fake = net(vm, part, uv)
            l1 = (fake[:, :3] * mask - garment * mask).abs().sum() / mask.sum().clamp(min=1) / 3
            lm = F.l1_loss(fake[:, 3:], mask)
            lp = perc(fake[:, :3] * mask, garment * mask).mean()
            loss = 10 * l1 + 10 * lm + 10 * lp
            if not torch.isfinite(loss):
                raise SystemExit('loss is not finite in epoch %d' % epoch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += [l1.item(), lm.item(), lp.item()]
        print('epoch %d/%d l1 %.4f mask %.4f lpips %.4f  %.1f s' % (epoch, args.epochs, *(tot / len(loader)),
                                                                   time.time() - t0), flush=True)
        if epoch % 10 == 0 or epoch == args.epochs:
            torch.save(net.state_dict(), os.path.join(out_dir, 'nt_%d.pth' % epoch))
    print('peak GPU MB', torch.cuda.max_memory_allocated() // 2 ** 20)


if __name__ == '__main__':
    main()
