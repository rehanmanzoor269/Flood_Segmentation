"""Plain U-Net (2 input channels: VV, VH -> 1 flood logit) + dataset + loss."""
import random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset
from data import read_tile, prepare


def build_model(arch="unet", in_ch=2, base=32, pretrained=True):
    """arch='unet': our own U-Net trained from scratch.
    arch='resnet34' (or any smp encoder name): TRANSFER LEARNING - U-Net with an ImageNet-pretrained encoder.
    The pretrained first conv layer is adapted to the SAR input channels by segmentation_models_pytorch."""
    if arch == "unet":
        return UNet(in_ch, base)
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=arch, encoder_weights="imagenet" if pretrained else None, in_channels=in_ch, classes=1)


def normalize(s1):
    return (np.clip(s1, -40, 10) + 15.0) / 15.0


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, in_ch=2, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(in_ch, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in range(depth)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for i in reversed(range(len(self.up))):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


def predict_prob(model, s1, device):
    """Legacy: raw (2,H,W) dB array with fixed normalisation."""
    return predict_prob_x(model, prepare({"s1": s1, "valid": np.ones(s1.shape[1:], bool)}), device)


@torch.no_grad()
def predict_prob_x(model, x_np, device):
    """x_np: prepared input (C,H,W) -> flood probability (H,W). Pads to a multiple of 32."""
    x = torch.from_numpy(x_np).unsqueeze(0).to(device)
    H, W = x.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return torch.sigmoid(model(x))[0, 0, :H, :W].cpu().numpy()


class TileDataset(Dataset):
    def __init__(self, root, tiles, crop=None, augment=False, repeat=1, norm="fixed", jrc=False):
        self.root, self.tiles, self.crop, self.augment, self.repeat = root, tiles, crop, augment, repeat
        self.norm, self.jrc = norm, jrc

    def __len__(self):
        return len(self.tiles) * self.repeat

    def __getitem__(self, i):
        d = read_tile(self.root, self.tiles[i % len(self.tiles)])
        x, y, m = prepare(d, self.norm, self.jrc), d["flood"], d["valid"]
        if self.crop:
            H, W = y.shape
            r, c = random.randint(0, H - self.crop), random.randint(0, W - self.crop)
            x, y, m = x[:, r:r + self.crop, c:c + self.crop], y[r:r + self.crop, c:c + self.crop], m[r:r + self.crop, c:c + self.crop]
        if self.augment:
            if random.random() < .5: x, y, m = x[:, :, ::-1], y[:, ::-1], m[:, ::-1]
            if random.random() < .5: x, y, m = x[:, ::-1], y[::-1], m[::-1]
            k = random.randint(0, 3)
            x, y, m = np.rot90(x, k, (1, 2)), np.rot90(y, k), np.rot90(m, k)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        return t(x), t(y)[None], t(m)[None]


def masked_loss(logits, y, m):
    """BCE + soft-Dice, both ignoring invalid pixels."""
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * m).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(logits) * m
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * m).sum() + 1)
    return bce + dice

