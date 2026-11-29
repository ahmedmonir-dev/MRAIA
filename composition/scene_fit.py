"""Optional changes around the blended garment. Each is off by default and needs no training.

clean_hand_mask (--clean_hands): trousers that DensePose labels as hand no longer cut holes into the garment.
LightMatcher    (--light_match): shifts the garment towards the camera's light, limited so its colour stays itself.
LongTopHider    (--hide_long_top): paints over the customer's own top where it hangs out below the new hem.
"""
import json
import os

import torch

from composition.garment_fit import HANDS, HEAD, TORSO, GarmentFitter, _box, _chroma, _dilate, _erode, _labels

LEGS = (7, 8, 9, 10, 11, 12, 13, 14)


def _warmth(bgr):
    # red minus blue relative to brightness: stays the same in shadow, unlike a plain colour difference
    return (bgr[..., 2] - bgr[..., 0]) / bgr.mean(-1).clamp(min=8.0)


def clean_hand_mask(frame, label, occlusion, alpha, skin, share=0.5):
    """Drop from the 'hand in front' mask what is much less warm-coloured than the customer's skin.
    Only where the garment would be; nothing changes while the skin colour is unknown or not warm itself."""
    if skin is None:
        return occlusion
    skin_warmth = float(_warmth(skin[0]))
    if skin_warmth < 0.15:
        return occlusion
    hand = (occlusion > 0.5) & _dilate(_labels(label, HANDS), 3) & ~_dilate(_labels(label, HEAD), 4)
    real = hand & (_box(_warmth(frame.float())[None], 1)[0] > share * skin_warmth)
    real = _erode(_dilate(real, 3), 2)        # closes nails and small shadows between the fingers
    return torch.where(hand & ~real & (alpha > 0.5), torch.zeros_like(occlusion), occlusion)


def light_statistic(bgr, mask, p=6.0):
    """Shades-of-grey illuminant estimate in linear light over `mask`: (3,) tensor, BGR, not normalised."""
    lin = (bgr[mask].float() / 255.0).pow(2.2)
    return lin.clamp(min=1e-4).pow(p).mean(0).pow(1.0 / p)


class LightMatcher:
    """gain = (light now / light in the garment's recording), softened by `strength`, limited and smoothed."""
    COLOUR_LIMIT = 1.12      # per channel, around the common brightness gain
    BRIGHT_LIMIT = 1.25

    def __init__(self, strength, reference):
        self.strength, self.reference, self.log_gain = strength, reference, None

    def reset(self):
        self.log_gain = None

    def target(self, frame, label):
        background = ~_dilate(label > 0, 12)
        if int(background.sum()) < 2000:
            return None
        ratio = torch.log(light_statistic(frame, background) / self.reference.to(frame.device))
        bright = ratio.mean()
        limit = lambda x, m: x.clamp(-torch.log(torch.tensor(m)).item(), torch.log(torch.tensor(m)).item())
        return (limit(bright * self.strength, self.BRIGHT_LIMIT) +
                limit((ratio - bright) * self.strength, self.COLOUR_LIMIT))

    def __call__(self, frame, label, garment):
        new = self.target(frame, label)
        if new is not None:
            self.log_gain = new if self.log_gain is None else self.log_gain + 0.05 * (new - self.log_gain)
        if self.log_gain is None:
            return garment
        return (garment.clamp(min=0) * (self.log_gain / 2.2).exp()).clamp(0, 255)


def load_light_reference(ckpt_dir, name):
    path = os.path.join(ckpt_dir, name, 'light_ref.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return torch.tensor(json.load(f)['bgr_linear'], dtype=torch.float32)


class LongTopHider:
    """Continue the visible trousers upwards, and the empty-scene photo (if given), over the own top below the hem.

    Leaves the frame alone when unsure: no known top colour, trousers hidden (long coat) or of the top's colour.
    shortcut: plain tops only, the top is found by colour; use a cloth segmentation network for patterned ones."""
    TOLERANCE = 60.0
    REACH = 0.6        # how far below the hem, as a fraction of the garment's height
    MIN_LEG = 400

    def __init__(self, plate=None):
        self.plate = plate         # uint8 (H, W, 3) tensor or None
        self.last = None
        self.helper = GarmentFitter()

    def __call__(self, frame, label, covered):
        self.last = None
        img = frame.float()
        rows = torch.nonzero(covered.any(1))
        under = covered & _labels(label, TORSO)
        if rows.numel() == 0 or int(under.sum()) < 500:
            return frame
        top, bottom = int(rows[0]), int(rows[-1])
        height = max(bottom - top, 1)
        # lower legs show the trousers: where the garment covers those too, they must not count as the top
        low_legs = _labels(label, LEGS[4:]) & ~covered
        if int(low_legs.sum()) < self.MIN_LEG:
            return frame
        trouser = img[low_legs][::7].median(0).values
        samples = img[under][::5]
        samples = samples[(samples - trouser).abs().amax(-1) > self.TOLERANCE]
        if samples.shape[0] < 0.3 * int(under.sum()) / 5:
            return frame          # hardly any top that differs from the trousers
        cloth = samples.median(0).values
        # one plain cloth has one chroma whatever its folds and shadows do to its brightness; a pattern has several
        cr, cb = _chroma(samples)
        # the mean, not the median: a half-and-half pattern has a median distance of zero
        if float((cr - cr.median()).abs().mean() + (cb - cb.median()).abs().mean()) > 12.0:
            return frame
        c_cr, c_cb = _chroma(img)
        # the same cloth in shadow: its chroma with at least a third of its brightness, and nearer to it than to the
        # trousers
        near_chroma = ((c_cr - cr.median()).abs() < 14.0) & ((c_cb - cb.median()).abs() < 14.0)
        bright = img.mean(-1)
        nearer = (img - cloth).abs().amax(-1) < (img - trouser).abs().amax(-1)
        like_top = near_chroma & nearer & (bright > cloth.mean() / 3.0)
        legs = _labels(label, LEGS)
        trousers = legs & ~_dilate(like_top, 4) & ~covered
        if int(trousers.sum()) < self.MIN_LEG:
            return frame
        ys = torch.arange(frame.shape[0], device=frame.device)[:, None]
        body = legs | _labels(label, TORSO)
        zone = body if self.plate is None else (body | (_dilate(body, int(0.1 * height)) & (label == 0)))
        zone = zone & like_top & ~covered & (ys > top + int(0.6 * height)) & (ys < bottom + int(self.REACH * height))
        linked, step = _dilate(covered, 4) & zone, 6
        for _ in range(int(self.REACH * height) // step + 1):
            linked = _dilate(linked, step) & zone
        if int(linked.sum()) < 50:
            return frame
        # also under the garment's hem, whose soft edge would let a line of the top through
        region = _dilate(linked, 5) & (body | (label == 0)) & (covered | _dilate(linked, 2))
        fill, reached = self.helper._fill_colour(img, _erode(trousers, 2), region)
        on_body = region & body & reached
        out = torch.where(on_body[..., None], fill, img)
        # further up than the fill reaches: the median trouser colour, so no stripe of the top is left
        rest = region & body & ~reached
        out = torch.where(rest[..., None], img[trousers][::7].median(0).values.expand_as(out), out)
        if self.plate is not None:
            out = torch.where((region & ~body)[..., None], self.plate.float(), out)
        soft = _box(region.float()[None], 1)[0][..., None] * region[..., None].float()
        self.last = region
        return (img + (out - img) * soft.clamp(0, 1)).round().clamp(0, 255).to(torch.uint8)


def demo():
    """Self-check on made-up 240x160 frames: a white top hanging over dark trousers, and the cases to leave alone."""
    h, w = 240, 160
    label = torch.zeros(h, w, dtype=torch.uint8)
    label[30:110, 40:120] = 1
    label[110:170, 40:120] = 7
    label[170:235, 40:120] = 11
    covered = torch.zeros(h, w, dtype=torch.bool)
    covered[30:112, 40:120] = True
    def frame(top, trousers, hem):
        f = torch.full((h, w, 3), 120, dtype=torch.uint8)
        f[30:hem, 40:120] = torch.tensor(top, dtype=torch.uint8)
        f[hem:235, 40:120] = torch.tensor(trousers, dtype=torch.uint8)
        return f
    hider = LongTopHider()
    white, navy = (200, 205, 210), (60, 30, 20)
    f = frame(white, navy, 140)
    out = hider(f, label, covered)
    assert (out[118:136, 50:110].float() - torch.tensor(navy)).abs().max() < 25     # the overhang became trousers
    assert torch.equal(out[:, :30], f[:, :30])                                       # the background did not change
    for f in (frame(navy, navy, 140), frame(white, white, 235), frame(white, navy, 112)):
        assert torch.equal(hider(f, label, covered), f)      # same colour, coat to the floor, no overhang
    # trousers labelled as hand leave the 'in front' mask, skin stays
    lab = torch.zeros(60, 60, dtype=torch.uint8)
    lab[10:50, 10:50] = 3
    f = torch.zeros(60, 60, 3, dtype=torch.uint8)
    f[:, :30], f[:, 30:] = torch.tensor([90, 120, 170], dtype=torch.uint8), torch.tensor([50, 30, 25], dtype=torch.uint8)
    occ, alpha = (lab > 0).float(), torch.ones(60, 60)
    skin = (torch.tensor([90.0, 120.0, 170.0]), None, None)
    got = clean_hand_mask(f, lab, occ, alpha, skin)
    assert got[20:40, 12:26].min() == 1 and got[20:40, 36:48].max() == 0
    assert torch.equal(clean_hand_mask(f, lab, occ, alpha, None), occ)     # skin unknown: nothing changes
    # light: same light gives no change; the result stays within the limits
    bg = torch.full((80, 80, 3), 100, dtype=torch.uint8)
    none = torch.zeros(80, 80, dtype=torch.uint8)
    ref = light_statistic(bg, none == 0)
    g = torch.full((80, 80, 3), 60.0)
    assert (LightMatcher(1.0, ref)(bg, none, g) - g).abs().max() < 0.5
    dark = (bg.float() * 0.3).to(torch.uint8)
    top = LightMatcher(1.0, ref)(dark, none, g).mean()
    assert 60 * (1 / LightMatcher.BRIGHT_LIMIT) ** (1 / 2.2) - 2 < top < 60
    print('ok')


if __name__ == '__main__':
    demo()
