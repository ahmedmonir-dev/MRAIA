"""Score garment networks on the held-out frames of their own recording (no augmentation, fp32, batch 1).

    python tools/eval_heldout.py --garments hoodie_A_vmsdp2ta hoodie_B_vmsdp2ta
    ... --garments hoodie_B_vmsdp2ta nt:checkpoints/hoodie_NT/nt_100.pth   (neural-texture prototype)

Scores the middle 30 frames of each held-out block (the 12 on each side are a gap to the training frames). Each
network is only comparable if it was trained with the same --holdout_ranges. All numbers are per frame, averaged
per block and then over blocks: frames inside a block are near-duplicates, so the blocks are the sample.
Metrics: LPIPS-AlexNet of garment over grey (colour and mask), lpips_near: the same within 30 px of the garment, LPIPS of the print crop, PSNR and SSIM inside the
true mask, mask IoU, alpha error on the outline, and tdiff: error of the frame-to-frame change (flicker).
"""
import argparse
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

from Datasets.upperbody_garment.upperbody_garment import UpperBodyGarment
from model.garment_model import make_pix2pix_model

RANGES = '159:213,530:584,902:956,1273:1327,1645:1699'
GAP = 12
HIGHER = {'psnr', 'ssim', 'iou'}


def blocks(ranges, gap=GAP):
    out = []
    for r in ranges.split(','):
        a, b = (int(v) for v in r.split(':'))
        out.append((a + gap, b - gap))
    return out


def load(path, ranges):
    ds = UpperBodyGarment(path, img_size=512)
    ds.randomaffine = lambda trans: trans     # no augmentation: the crop of the dataset itself
    index = {int(os.path.basename(f).split('_')[0]): i for i, f in enumerate(ds.image_list)}
    return ds, [(b, [index[n] for n in range(*b) if n in index]) for b in blocks(ranges)]


def load_network(name, ckpt_dir):
    if not name.startswith('nt:'):
        return make_pix2pix_model(name, 6, output_nc=4, ckpt_dir=ckpt_dir, on_gpu=True).eval()
    from model.neural_texture import NeuralTextureNet
    net = NeuralTextureNet()
    net.load_state_dict(torch.load(name[3:], map_location='cpu', weights_only=True))
    return net.cuda().eval()


def print_box(rgb, mask):
    """Bounding box of the coloured print: bright saturated pixels inside the garment. None if there is little."""
    hsv = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] > 110) & (hsv[..., 2] > 90) & (mask > 0.9)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if m.sum() < 0.01 * (mask > 0.9).sum():
        return None
    ys, xs = np.nonzero(m)
    return (*np.percentile(ys, [1, 99]).astype(int), *np.percentile(xs, [1, 99]).astype(int))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--garments', nargs='+', required=True)
    ap.add_argument('--ckpt_dir', default='./rtv_ckpts')
    ap.add_argument('--dataset_path', default='./PerGarmentDatasets/brown_hoodie')
    ap.add_argument('--ranges', default=RANGES)
    ap.add_argument('--out', default=None, help='write all numbers to this JSON')
    ap.add_argument('--sheet', default=None, help='write a real/garment contact sheet, one frame per block')
    args = ap.parse_args()
    ds, held = load(args.dataset_path, args.ranges)
    models = {n: load_network(n, args.ckpt_dir) for n in args.garments}
    nt = None
    if any(n.startswith('nt:') for n in args.garments):     # the neural-texture prototype needs the full IUV
        from Training.neural_texture_training import NeuralTextureDataset
        nt = NeuralTextureDataset(args.dataset_path, img_size=512)
        nt.randomaffine = lambda trans: trans
    alex = lpips.LPIPS(net='alex', verbose=False).cuda().eval()
    result, sheet = {n: {} for n in models}, []
    with torch.no_grad():
        for (a, b), idx in held:
            prev = {}
            acc = {n: {} for n in models}
            for i, k in enumerate(idx):
                g, vm, dp, m = ds[k]
                inp = torch.cat([vm, dp])[None]
                real = (g * m).clamp(-1, 1)          # garment over mid grey (0 in [-1, 1])
                mask = m[0]
                real01 = (g.permute(1, 2, 0) * 0.5 + 0.5).cpu().numpy()
                box = print_box(real01, mask.cpu().numpy())
                inside = mask > 0.5
                edge = ((F.max_pool2d(m[None], 9, 1, 4) - -F.max_pool2d(-m[None], 9, 1, 4))[0, 0] > 0.1)
                row = [real]
                for n, net in models.items():
                    if n.startswith('nt:'):
                        _, nvm, _, part, uv = nt[k]
                        out = net(nvm[None], part[None], uv[None]).float()[0]
                    else:
                        out = net.forward(inp).float()[0]
                    fm = out[3].clamp(0, 1)
                    fake = (out[:3] * fm).clamp(-1, 1)
                    err = ((out[:3].clamp(-1, 1) - g) * 0.5)[:, inside]
                    s = {'lpips': alex(fake[None], real[None]).item(),
                         'psnr': -10 * torch.log10(err.pow(2).mean().clamp(min=1e-8)).item(),
                         'iou': ((fm > 0.5) & inside).sum().item() / max(((fm > 0.5) | inside).sum().item(), 1),
                         'edge_alpha': (fm - mask).abs()[edge].mean().item()}
                    _, smap = structural_similarity((real * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy(),
                                                    (fake * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy(),
                                                    channel_axis=2, data_range=1.0, full=True)
                    s['ssim'] = float(smap.mean(2)[inside.cpu().numpy()].mean())
                    # the same without the far background: ghosts there are cut by the mirror's --alpha_gate
                    near = F.max_pool2d(m[None], 61, 1, 30)[0]
                    s['lpips_near'] = alex((fake * near)[None], real[None]).item()
                    if box is not None:
                        y0, y1, x0, x1 = box
                        if min(y1 - y0, x1 - x0) >= 40:
                            s['print_lpips'] = alex(fake[None, :, y0:y1, x0:x1], real[None, :, y0:y1, x0:x1]).item()
                    if n in prev:
                        pf, pr = prev[n]
                        s['tdiff'] = ((fake - pf) - (real - pr)).abs()[:, inside].mean().item() * 127.5
                    prev[n] = (fake, real)
                    for key, v in s.items():
                        acc[n].setdefault(key, []).append(v)
                    row.append(fake)
                if i == len(idx) // 2:
                    sheet.append(torch.cat(row, 2))
            for n in models:
                result[n]['%d:%d' % (a, b)] = {k: float(np.mean(v)) for k, v in acc[n].items()}
    keys = ['lpips', 'lpips_near', 'print_lpips', 'psnr', 'ssim', 'iou', 'edge_alpha', 'tdiff']
    print('%-24s %-10s %s' % ('network', 'block', ' '.join('%11s' % k for k in keys)))
    for n, per in result.items():
        for blk, s in per.items():
            print('%-24s %-10s %s' % (n, blk, ' '.join('%11.4f' % s.get(k, float('nan')) for k in keys)))
        mean = {k: float(np.mean([s[k] for s in per.values() if k in s])) for k in keys if any(k in s for s in per.values())}
        print('%-24s %-10s %s' % (n, 'MEAN', ' '.join('%11.4f' % mean.get(k, float('nan')) for k in keys)))
        result[n]['mean'] = mean
    base = args.garments[0]
    for n in args.garments[1:]:
        wins = {k: '%d/%d' % (sum((result[n][b][k] > result[base][b][k]) == (k in HIGHER) for b in result[n]
                                  if b != 'mean' and k in result[n][b] and k in result[base][b]),
                              sum(b != 'mean' and k in result[n][b] for b in result[n])) for k in keys}
        print('blocks where %s beats %s: %s' % (n, base, wins))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=1)
    if args.sheet:
        img = (torch.cat(sheet, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()[..., ::-1]
        cv2.imwrite(args.sheet, (img * 255).astype(np.uint8))


if __name__ == '__main__':
    assert blocks('159:213', 12) == [(171, 201)]
    main()
