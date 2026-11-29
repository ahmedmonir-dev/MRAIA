import torch
import torch.nn as nn
import torch.nn.functional as F

N_PARTS = 24


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.GroupNorm(8, b), nn.LeakyReLU(0.2, True),
                         nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.LeakyReLU(0.2, True))


class NeuralTextureNet(nn.Module):
    """Per-garment texture looked up at the DensePose surface coordinates, rendered by a small U-Net.

    The texture is the garment; the U-Net is meant to be shared over garments later. Output as pix2pixHD_RGBA:
    4 channels, RGB in [-1, 1] and alpha in [0, 1].
    """

    def __init__(self, channels=16, size=128, width=48):
        super().__init__()
        self.texture = nn.Parameter(torch.randn(N_PARTS, channels, size, size) * 0.1)
        w = width
        self.d0, self.d1, self.d2, self.d3, self.d4 = (block(channels + 3 + 3, w), block(w, 2 * w, 2),
                                                       block(2 * w, 4 * w, 2), block(4 * w, 8 * w, 2),
                                                       block(8 * w, 8 * w, 2))
        self.u3, self.u2, self.u1, self.u0 = (block(16 * w, 4 * w), block(8 * w, 2 * w), block(4 * w, w),
                                              block(2 * w, w))
        self.out = nn.Conv2d(w, 4, 1)

    def sample(self, part, uv):
        """part: (N, H, W) long, 0 = no body; uv: (N, 2, H, W) in [0, 1]."""
        b, h, w = part.shape
        size = self.texture.shape[-1]
        tex = self.texture.permute(1, 0, 2, 3).reshape(self.texture.shape[1], N_PARTS * size, size)[None]
        # parts stacked vertically; half a texel of margin keeps bilinear lookups inside the own part
        row = (part.clamp(min=1) - 1).float()
        v = (row * size + uv[:, 1].clamp(0, 1) * (size - 1) + 0.5) / (N_PARTS * size) * 2 - 1
        u = (uv[:, 0].clamp(0, 1) * (size - 1) + 0.5) / size * 2 - 1
        grid = torch.stack([u, v], -1)
        out = F.grid_sample(tex.expand(b, -1, -1, -1), grid, mode='bilinear', align_corners=False)
        return out * (part > 0).float()[:, None]

    def forward(self, vm, part, uv):
        t = self.sample(part, uv)
        geo = torch.cat([(part > 0).float()[:, None], uv * (part > 0).float()[:, None]], 1)
        x0 = self.d0(torch.cat([t, vm, geo], 1))
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        x4 = self.d4(x3)
        up = lambda x: F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        y = self.u3(torch.cat([up(x4), x3], 1))
        y = self.u2(torch.cat([up(y), x2], 1))
        y = self.u1(torch.cat([up(y), x1], 1))
        y = self.u0(torch.cat([up(y), x0], 1))
        o = self.out(y)
        return torch.cat([torch.tanh(o[:, :3]), torch.sigmoid(o[:, 3:])], 1)


def demo():
    net = NeuralTextureNet(channels=4, size=8, width=8)
    with torch.no_grad():
        for p in range(N_PARTS):
            net.texture[p] = p
    part = torch.arange(1, N_PARTS + 1).view(1, 4, 6)
    for value in (0.0, 0.5, 1.0):     # no part may bleed into its neighbour at any coordinate
        s = net.sample(part, torch.full((1, 2, 4, 6), value))
        assert torch.allclose(s[0, 0], (part[0] - 1).float(), atol=1e-4), value
    assert net.sample(torch.zeros_like(part), torch.zeros(1, 2, 4, 6)).abs().max() == 0
    assert net(torch.zeros(1, 3, 64, 64), torch.ones(1, 64, 64).long(), torch.zeros(1, 2, 64, 64)).shape == (1, 4, 64, 64)
    print('ok,', sum(p.numel() for p in NeuralTextureNet().parameters()) / 1e6, 'M weights')


if __name__ == '__main__':
    demo()
