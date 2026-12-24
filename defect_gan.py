"""
defect_gan.py - Mask-conditioned GAN that synthesizes surface defects on real defect-free images.

The generator G receives a real defect-free image I_n, a binary defect mask M, a noise vector z and a
class label c, and changes the image only inside the mask:

    I'    = I_n + a * tanh(G(I_n, M, z, c))           (bounded change of the real background, a = 0.5)
    I_syn = M~ * I' + (1 - M~) * I_n                   (Eq. 1; M~ = M feathered with a 1 px Gaussian)

The discriminator D has a shared U-Net backbone and three heads:
    mask head    rendered defects -> their mask, real defect-free images -> 0, I_syn -> 0   (Eq. 2)
                 G is rewarded when D finds a defect exactly at M in I_syn                    (Eq. 3)
    class head   rendered defects -> their class; G is rewarded when I_syn gets class c      (Eq. 4)
    domain head  real images -> 0, I_syn -> M, real-domain negatives I_neg -> 0              (Eq. 5)
                 G is rewarded when the synthesized pixels look real                          (Eq. 6)
I_neg = I_n + M * shift are real images with an intensity change inside a mask region, so that the
domain head judges pixel statistics instead of the mere presence of a defect. A diversity term
rewards different outputs for different z. The rendered images are only seen by D, never by G.

USAGE
    python defect_gan.py --mode train                  train the GAN on --data
    python defect_gan.py --mode generate               write the synthetic dataset (procedural masks)
    python defect_gan.py --mode demo                   a few examples per class from --bg images only
    python defect_gan.py --mode mask_preview           example procedural masks and their size range
    python defect_gan.py --mode check                  same background/mask/z rendered as every class
    Other settings: edit the Config class below.

DATA LAYOUT (--data)
    <data>/bump/x/*.png      rendered defect images      <data>/bump/y/*.png      masks (same names)
    <data>/dent/x, dent/y    ...                         <data>/scratch/x, scratch/y
    <data>/non-defective_img/*.png                       real defect-free images (backgrounds)
"""
import argparse
import math
import os
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parent


# =====================================================================================
# Configuration (values used in the paper)
# =====================================================================================
@dataclass
class Config:
    mode: str = "train"                  # train | generate | demo | mask_preview | check

    # data
    data_root: str = str(ROOT / "data")
    classes: tuple = ("bump", "dent", "scratch")         # label = index in this tuple
    bg_folder: str = "non-defective_img"
    image_size: int = 256
    channels: int = 1                                    # grey-scale images

    # model
    z_dim: int = 64
    emb_dim: int = 64
    g_base: int = 64
    d_base: int = 32
    upsample_mode: str = "bilinear"
    residual_scale: float = 0.5                          # a in I' = I + a * tanh(G)

    # loss weights (lambdas in Eqs. 7 and 8)
    lambda_mask: float = 1.0
    lambda_cls: float = 1.0
    lambda_domain: float = 1.0
    lambda_div: float = 0.2

    # loss details
    mask_pos_weight: float = 10.0                        # weight of defect pixels in pixel-wise losses
    use_dice: bool = True                                # mask head: weighted BCE + Dice
    feather_sigma: float = 1.0                           # Gaussian feathering of M in Eq. 1 (px)
    use_negatives: bool = True                           # real-domain negatives I_neg
    neg_shift_min: float = 0.1                           # intensity shift of I_neg (images in [-1, 1])
    neg_shift_max: float = 0.4

    # training
    batch_size: int = 4
    steps: int = 30_000
    lr_g: float = 2e-4
    lr_d: float = 1e-4
    beta1: float = 0.5
    beta2: float = 0.999
    resume: bool = True                                  # continue from out_dir/ckpt_latest.pt
    amp: bool = True                                     # bf16 mixed precision when supported

    # output
    out_dir: str = str(ROOT / "runs" / "defect_gan")
    log_every: int = 100
    sample_every: int = 1000
    ckpt_every: int = 2000
    snapshot_every: int = 5_000                          # G-only copy every N steps

    # generation
    gen_ckpt: str = str(ROOT / "checkpoints" / "defect_gan_G_step030000.pt")
    gen_out: str = str(ROOT / "synthetic_dataset")
    n_generate: int = 15_000                             # split evenly over the classes (5000 each)
    demo_per_class: int = 3

    # masks: "render" = masks of the rendered defects, "procedural" = random blobs/curves, "mix"
    train_mask_source: str = "render"                    # generator masks during GAN training
    mask_source: str = "procedural"                      # masks of the generated dataset
    procedural_share: float = 0.5                        # share of procedural masks in "mix"
    proc_blob_area: dict = field(default_factory=lambda: {"bump": (1, 2000), "dent": (1, 2000)})
    proc_blob_elongation: tuple = (1.0, 2.5)             # longest / shortest axis of a blob
    proc_scratch_length: tuple = (6, 250)                # px along the curve (256 x 256 image)
    proc_scratch_width: tuple = (1, 3)                   # px
    proc_defects_per_image: tuple = (1, 2)               # min, max defects per image

    num_workers: int = 0 if os.name == "nt" else 4
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def num_classes(self):
        return len(self.classes)


# =====================================================================================
# Data
# =====================================================================================
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def resize_mask(mask, size):
    """Max-pool based resize so that tiny defects never disappear."""
    if tuple(mask.shape[-2:]) == tuple(size):
        return mask
    if mask.shape[-1] > size[-1]:
        return F.adaptive_max_pool2d(mask, size)
    return F.interpolate(mask, size=size, mode="nearest")


def load_image(path, size, channels):
    img = Image.open(path).convert("L" if channels == 1 else "RGB")
    if img.size != (size, size):
        img = TF.resize(img, [size, size], antialias=True)
    return TF.to_tensor(img) * 2 - 1                     # [-1, 1]


def load_mask(path, size):
    m = (TF.to_tensor(Image.open(path).convert("L")) > 0.5).float()
    return resize_mask(m[None], (size, size))[0]


def pair_x_y(class_dir):
    xs, ys = list_images(class_dir / "x"), list_images(class_dir / "y")
    by_stem = {p.stem: p for p in ys}
    pairs = [(x, by_stem[x.stem]) for x in xs if x.stem in by_stem]
    if len(pairs) < len(xs):
        print(f"  [warn] {class_dir.name}: {len(xs) - len(pairs)} images in x have no mask in y (skipped)")
    return pairs


class DefectDataset(Dataset):
    """Rendered defect images (x), masks (y) and class labels from <data>/<class>/{x,y}."""

    def __init__(self, cfg):
        self.cfg, self.items = cfg, []
        for label, name in enumerate(cfg.classes):
            pairs = pair_x_y(Path(cfg.data_root) / name)
            self.items += [(x, y, label) for x, y in pairs]
            print(f"  {name:<10} label {label}: {len(pairs)} image/mask pairs")
        if not self.items:
            raise RuntimeError("No defect image/mask pairs found")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        xp, yp, c = self.items[i]
        x = load_image(xp, self.cfg.image_size, self.cfg.channels)
        m = load_mask(yp, self.cfg.image_size)
        if random.random() < 0.5:
            x, m = x.flip(-1), m.flip(-1)
        if random.random() < 0.5:
            x, m = x.flip(-2), m.flip(-2)
        return x, m, c


class BackgroundDataset(Dataset):
    """Real defect-free images."""

    def __init__(self, cfg, folder=None):
        self.cfg = cfg
        self.paths = list_images(folder or Path(cfg.data_root) / cfg.bg_folder)
        print(f"  backgrounds: {len(self.paths)} images")
        if not self.paths:
            raise RuntimeError("No defect-free images found")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = load_image(self.paths[i], self.cfg.image_size, self.cfg.channels)
        if random.random() < 0.5:
            x = x.flip(-1)
        if random.random() < 0.5:
            x = x.flip(-2)
        return x


def check_layout(cfg):
    root = Path(cfg.data_root)
    expected = [root / c / s for c in cfg.classes for s in ("x", "y")] + [root / cfg.bg_folder]
    missing = [str(p) for p in expected if not p.is_dir()]
    if missing:
        raise FileNotFoundError("Missing folders:\n  " + "\n  ".join(missing))


def infinite(loader):
    while True:
        yield from loader


# =====================================================================================
# Procedural masks
# =====================================================================================
def _log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _blob(draw, size, area, elong, rng):
    """Irregular ellipse: random axis ratio, rotation and a wobbly outline."""
    r = math.sqrt(area / math.pi)
    e = rng.uniform(*elong)
    a, b = r * math.sqrt(e), r / math.sqrt(e)
    m = int(math.ceil(a)) + 2
    cx, cy = rng.uniform(m, size - m), rng.uniform(m, size - m)
    rot = rng.uniform(0, math.pi)
    harm = [(k, rng.uniform(0, 0.12) / k, rng.uniform(0, 2 * math.pi)) for k in range(2, 6)]
    pts = []
    for phi in np.linspace(0, 2 * math.pi, 48, endpoint=False):
        f = 1 + sum(amp * math.cos(k * phi + ph) for k, amp, ph in harm)
        x, y = a * f * math.cos(phi), b * f * math.sin(phi)
        pts.append((cx + x * math.cos(rot) - y * math.sin(rot), cy + x * math.sin(rot) + y * math.cos(rot)))
    draw.polygon(pts, fill=255)
    draw.point((round(cx), round(cy)), fill=255)         # tiny blobs: at least one pixel


def _scratch(draw, size, length, width, rng):
    """Thin curved line: a path whose heading drifts slowly (random walk)."""
    x, y = rng.uniform(0.1 * size, 0.9 * size), rng.uniform(0.1 * size, 0.9 * size)
    heading, turn = rng.uniform(0, 2 * math.pi), rng.normal(0, 0.01)
    pts = [(x, y)]
    for _ in range(max(2, int(length))):
        turn = 0.9 * turn + rng.normal(0, 0.006)
        heading += turn
        x, y = x + math.cos(heading), y + math.sin(heading)
        pts.append((x, y))
    draw.line(pts, fill=255, width=int(width), joint="curve")


def procedural_mask(cfg, cls_name, rng):
    """One binary mask (1, S, S); sizes are given for a 256 x 256 image and scaled to S."""
    from PIL import ImageDraw
    S = cfg.image_size
    k = S / 256
    img = Image.new("L", (S, S), 0)
    draw = ImageDraw.Draw(img)
    for _ in range(rng.integers(cfg.proc_defects_per_image[0], cfg.proc_defects_per_image[1] + 1)):
        if "scratch" in cls_name.lower():
            length = _log_uniform(rng, *cfg.proc_scratch_length) * k
            width = max(1, round(rng.uniform(cfg.proc_scratch_width[0], cfg.proc_scratch_width[1] + 1) - 0.5) * k)
            _scratch(draw, S, length, width, rng)
        else:
            lo, hi = cfg.proc_blob_area.get(cls_name.lower(), (4, 2000))
            _blob(draw, S, _log_uniform(rng, lo, hi) * k * k, cfg.proc_blob_elongation, rng)
    return torch.from_numpy((np.asarray(img) > 127).astype(np.float32))[None]


def maybe_procedural(masks, labels, cfg, source, rng):
    """Replace masks by procedural ones: all ("procedural"), a share ("mix") or none ("render")."""
    if source == "render":
        return masks
    out = masks.clone()
    for i, c in enumerate(labels.tolist()):
        if source == "procedural" or rng.random() < cfg.procedural_share:
            out[i] = procedural_mask(cfg, cfg.classes[c], rng).to(masks.device)
    return out


# =====================================================================================
# Generator: encoder-decoder; the class-aware mask map modulates the features (spatial control),
# [z, emb(c)] modulates them channel-wise (style)
# =====================================================================================
class MaskModulation(nn.Module):
    """Per-pixel scale and shift predicted from S = onehot(c) * M."""

    def __init__(self, ch, sem_ch, hidden=64):
        super().__init__()
        self.norm = nn.InstanceNorm2d(ch, affine=False)
        self.shared = nn.Sequential(nn.Conv2d(sem_ch, hidden, 3, padding=1), nn.ReLU(inplace=True))
        self.gamma = nn.Conv2d(hidden, ch, 3, padding=1)
        self.beta = nn.Conv2d(hidden, ch, 3, padding=1)

    def forward(self, x, sem):
        h = self.shared(resize_mask(sem, x.shape[-2:]))
        return self.norm(x) * (1 + self.gamma(h)) + self.beta(h)


class FiLM(nn.Module):
    """Channel-wise scale and shift from the [z, emb(c)] vector."""

    def __init__(self, style_dim, ch):
        super().__init__()
        self.fc = nn.Linear(style_dim, 2 * ch)

    def forward(self, x, s):
        g, b = self.fc(s).chunk(2, dim=1)
        return x * (1 + g[..., None, None]) + b[..., None, None]


class GenUpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, style_dim, sem_ch, upsample_mode="bilinear"):
        super().__init__()
        up = (nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
              if upsample_mode == "bilinear" else nn.Upsample(scale_factor=2, mode="nearest"))
        self.up = nn.Sequential(up, nn.Conv2d(in_ch, out_ch, 3, padding=1))
        self.conv = nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1)
        self.mod = MaskModulation(out_ch, sem_ch)
        self.film = FiLM(style_dim, out_ch)

    def forward(self, x, skip, sem, s):
        x = self.conv(torch.cat([self.up(x), skip], dim=1))
        return F.leaky_relu(self.film(self.mod(x, sem), s), 0.2)


class Generator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C, b, style_dim = cfg.channels, cfg.g_base, 256
        K = self.num_classes = cfg.num_classes
        self.residual_scale = cfg.residual_scale
        self.embed = nn.Embedding(cfg.num_classes, cfg.emb_dim)
        self.style = nn.Sequential(
            nn.Linear(cfg.z_dim + cfg.emb_dim, style_dim), nn.LeakyReLU(0.2, True),
            nn.Linear(style_dim, style_dim), nn.LeakyReLU(0.2, True))

        chs = [b, b * 2, b * 4, b * 8, b * 8]                    # 256 -> 8
        self.inc = nn.Sequential(nn.Conv2d(C + K, b, 3, padding=1), nn.LeakyReLU(0.2, True))
        self.downs = nn.ModuleList()
        prev = b
        for ch in chs:
            self.downs.append(nn.Sequential(
                nn.Conv2d(prev, ch, 4, 2, 1), nn.InstanceNorm2d(ch, affine=True), nn.LeakyReLU(0.2, True)))
            prev = ch

        self.mid = nn.Conv2d(prev, prev, 3, padding=1)
        self.mid_mod = MaskModulation(prev, K)
        self.mid_film = FiLM(style_dim, prev)

        self.ups = nn.ModuleList()
        for skip_ch in reversed([b] + chs[:-1]):
            self.ups.append(GenUpBlock(prev, skip_ch, skip_ch, style_dim, K, cfg.upsample_mode))
            prev = skip_ch
        self.out = nn.Conv2d(prev, C, 3, padding=1)

    def forward(self, img, mask, z, c):
        s = self.style(torch.cat([z, self.embed(c)], dim=1))
        sem = F.one_hot(c, self.num_classes).to(mask.dtype)[:, :, None, None] * mask   # (B, K, H, W)
        x = self.inc(torch.cat([img, sem], dim=1))
        feats = [x]
        for down in self.downs:
            x = down(x)
            feats.append(x)
        feats.pop()
        x = F.leaky_relu(self.mid_film(self.mid_mod(self.mid(x), sem), s), 0.2)
        for up in self.ups:
            x = up(x, feats.pop(), sem, s)
        out = torch.tanh(self.out(x))
        if self.residual_scale > 0:                      # bounded change of the real background
            return (img + self.residual_scale * out).clamp(-1, 1)
        return out


# =====================================================================================
# Discriminator: shared U-Net backbone (full-resolution features for the pixel-wise heads)
# =====================================================================================
class DUp(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = spectral_norm(nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1))

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return F.leaky_relu(self.conv(torch.cat([x, skip], dim=1)), 0.2)


class Discriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C, b = cfg.channels, cfg.d_base
        chs = [b, b * 2, b * 4, b * 8, b * 8]
        self.inc = spectral_norm(nn.Conv2d(C, b, 3, padding=1))
        self.downs = nn.ModuleList()
        prev = b
        for ch in chs:
            self.downs.append(spectral_norm(nn.Conv2d(prev, ch, 4, 2, 1)))
            prev = ch

        # class head: global context (avg + max of the bottleneck) + full-resolution features
        # pooled inside the defect region, so that a defect of a few pixels is not lost
        self.cls_head = nn.Sequential(
            spectral_norm(nn.Linear(2 * prev + b, prev)), nn.LeakyReLU(0.2, True),
            spectral_norm(nn.Linear(prev, cfg.num_classes)))

        self.ups = nn.ModuleList()
        for skip_ch in reversed([b] + chs[:-1]):
            self.ups.append(DUp(prev, skip_ch, skip_ch))
            prev = skip_ch

        def pixel_head():
            return nn.Sequential(spectral_norm(nn.Conv2d(b, b, 3, padding=1)), nn.LeakyReLU(0.2, True),
                                 spectral_norm(nn.Conv2d(b, 1, 1)))

        self.mask_head = pixel_head()
        self.domain_head = pixel_head()

    def forward(self, x, roi=None):
        """roi: known defect mask (B, 1, H, W) for the class pooling in training; None = pool where the
        mask head points."""
        h = F.leaky_relu(self.inc(x), 0.2)
        feats = [h]
        for down in self.downs:
            h = F.leaky_relu(down(h), 0.2)
            feats.append(h)
        feats.pop()
        deep = torch.cat([h.mean((2, 3)), h.amax((2, 3))], dim=1)

        for up in self.ups:
            h = up(h, feats.pop())
        mask = self.mask_head(h)
        domain = self.domain_head(h)

        attn = torch.softmax(mask.detach().float().flatten(2), dim=-1)          # (B, 1, H*W)
        if roi is not None:
            w = roi.float().flatten(2)
            area = w.sum(-1, keepdim=True)
            attn = torch.where(area > 0, w / area.clamp_min(1e-6), attn)
        local = (h.float().flatten(2) * attn).sum(-1)                           # (B, b)
        cls = self.cls_head(torch.cat([deep.float(), local], dim=1))
        return {"mask": mask, "domain": domain, "cls": cls}


# =====================================================================================
# Blending, negatives, losses
# =====================================================================================
def feather(m, sigma):
    """Gaussian-feathered mask; the core stays exactly 1 so the label M remains exact."""
    if sigma <= 0:
        return m
    k = 2 * math.ceil(3 * sigma) + 1
    x = torch.arange(k, device=m.device, dtype=m.dtype) - k // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    p = k // 2
    blurred = F.conv2d(F.pad(m, (p, p, p, p), mode="replicate"), g.view(1, 1, 1, k))
    blurred = F.conv2d(blurred, g.view(1, 1, k, 1))
    return torch.maximum(blurred, m)


def blend(fake, bg, m_soft):
    """Eq. 1: only the mask region is replaced."""
    return m_soft * fake + (1 - m_soft) * bg


def real_domain_negatives(bg, m, cfg):
    """I_neg = I + M * shift: real pixels brightened or darkened inside a defect-shaped mask.
    Camera noise and texture are untouched, so these are labelled real (domain 0).
    The shift is limited so that nothing clips."""
    B, dev = bg.shape[0], bg.device
    ms = feather(m, random.uniform(0.0, 1.5 * cfg.feather_sigma))
    inside = m.expand_as(bg) > 0
    vmax = torch.where(inside, bg, torch.full_like(bg, -1e3)).amax((1, 2, 3))
    vmin = torch.where(inside, bg, torch.full_like(bg, 1e3)).amin((1, 2, 3))
    room_up, room_down = (1 - vmax).clamp_min(0), (1 + vmin).clamp_min(0)

    lo, hi = cfg.neg_shift_min, cfg.neg_shift_max
    go_up = torch.rand(B, device=dev) < 0.5                       # bright or dark
    go_up = torch.where(room_down < lo, torch.ones_like(go_up), go_up)
    go_up = torch.where(room_up < lo, torch.zeros_like(go_up), go_up)
    room = torch.where(go_up, room_up, room_down)
    mag = torch.minimum(lo + (hi - lo) * torch.rand(B, device=dev), 0.9 * room)
    shift = (go_up.float() * 2 - 1) * mag
    return bg + ms * shift.view(B, 1, 1, 1)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits.float())
    num = 2 * (p * target).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps
    return (1 - num / den).mean()


def mask_loss(logits, target, cfg):
    pw = torch.tensor([cfg.mask_pos_weight], device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=pw)
    return loss + dice_loss(logits, target) if cfg.use_dice else loss


def domain_loss(logits, target, cfg, weight=None):
    """weight lets zero-target terms count defect pixels as much as pos_weight does for targets of 1."""
    pw = torch.tensor([cfg.mask_pos_weight], device=logits.device)
    return F.binary_cross_entropy_with_logits(logits.float(), target, weight=weight, pos_weight=pw)


def diversity_loss(f1, f2, z1, z2, m, tau=1.0):
    """Different z must give different defects. Outputs are smoothed first, so that pixel-level
    speckle does not count as diversity."""
    f1, f2 = F.avg_pool2d(f1.float(), 3, 1, 1), F.avg_pool2d(f2.float(), 3, 1, 1)
    area = m.sum((1, 2, 3)).clamp_min(1.0) * f1.shape[1]
    d_img = ((f1 - f2).abs() * m).sum((1, 2, 3)) / area
    d_z = (z1 - z2).abs().mean(1)
    return -torch.clamp(d_img / d_z, max=tau).mean()


def inside_prob(logits, m):
    """Mean predicted probability inside the mask (logging)."""
    return ((torch.sigmoid(logits.float()) * m).sum() / m.sum().clamp_min(1)).item()


def set_requires_grad(net, flag):
    for p in net.parameters():
        p.requires_grad_(flag)


def save_gray(t, path):
    """Save a [0, 1] tensor (C, H, W) as an 8-bit image."""
    a = (t.detach().clamp(0, 1) * 255).round().byte().cpu()
    if a.shape[0] == 1:
        Image.fromarray(a[0].numpy(), "L").save(path)
    else:
        Image.fromarray(a.permute(1, 2, 0).numpy(), "RGB").save(path)


# =====================================================================================
# Training
# =====================================================================================
@torch.no_grad()
def save_samples(G, fixed, cfg, path):
    bg, m, c, z = fixed
    syn = blend(G(bg, m, z, c), bg, feather(m, cfg.feather_sigma))
    neg = real_domain_negatives(bg, m, cfg)
    # rows: background | mask | synthesized I_syn | real-domain negative I_neg
    save_image(torch.cat([bg, (m * 2 - 1).expand_as(bg), syn, neg], 0) * 0.5 + 0.5, path, nrow=bg.shape[0])


def train(cfg):
    assert cfg.image_size % 32 == 0, "image_size must be divisible by 32"
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    dev = torch.device(cfg.device)
    out = Path(cfg.out_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt_latest.pt"

    check_layout(cfg)
    print("Dataset:")
    defect_ds, bg_ds = DefectDataset(cfg), BackgroundDataset(cfg)
    kw = dict(batch_size=cfg.batch_size, shuffle=True, drop_last=True,
              num_workers=cfg.num_workers, pin_memory=dev.type == "cuda",
              persistent_workers=cfg.num_workers > 0)
    defect_it, bg_it = infinite(DataLoader(defect_ds, **kw)), infinite(DataLoader(bg_ds, **kw))

    G, D = Generator(cfg).to(dev), Discriminator(cfg).to(dev)
    opt_g = torch.optim.Adam(G.parameters(), cfg.lr_g, betas=(cfg.beta1, cfg.beta2))
    opt_d = torch.optim.Adam(D.parameters(), cfg.lr_d, betas=(cfg.beta1, cfg.beta2))
    start = 0
    if cfg.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        start = ck["step"]
        print(f"Resumed from {ckpt_path} at step {start}")
    torch.backends.cudnn.benchmark = True
    print(f"G {sum(p.numel() for p in G.parameters()) / 1e6:.1f}M params | "
          f"D {sum(p.numel() for p in D.parameters()) / 1e6:.1f}M params | device {dev}")

    def save_ckpt(step):
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(), "step": step, "cfg": asdict(cfg)}, ckpt_path)

    use_amp = cfg.amp and dev.type == "cuda" and torch.cuda.is_bf16_supported()

    def amp_ctx():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp)

    B, fixed = cfg.batch_size, None
    mask_rng = np.random.default_rng(cfg.seed)
    for step in range(start, cfg.steps):
        bg = next(bg_it).to(dev)
        x_img, x_mask, x_cls = (t.to(dev) for t in next(defect_it))

        # G draws the masks/labels of the rendered defects (shuffled) on real defect-free images
        perm = torch.randperm(B, device=dev)
        m, c = x_mask[perm], x_cls[perm]
        m = maybe_procedural(m, c, cfg, cfg.train_mask_source, mask_rng)
        m_soft = feather(m, cfg.feather_sigma)
        z = torch.randn(B, cfg.z_dim, device=dev)
        if fixed is None:
            n = min(B, 8)
            fixed = (bg[:n].clone(), m[:n].clone(), c[:n].clone(), z[:n].clone())

        zeros = torch.zeros_like(m)
        defect_w = 1 + cfg.mask_pos_weight * m_soft      # same weight for defect pixels in every term

        # ---------------- Discriminator (Eqs. 2, 4, 5 -> Eq. 7) ----------------
        set_requires_grad(D, True)
        with amp_ctx():
            fake = G(bg, m, z, c)
            syn = blend(fake.float(), bg, m_soft)                                 # Eq. 1
            neg = real_domain_negatives(bg, m, cfg)
            o = D(torch.cat([x_img, bg, syn.detach(), neg], 0), roi=torch.cat([x_mask, zeros, m, m], 0))
        o_x, o_b, o_f, o_n = ({k: v.chunk(4)[i] for k, v in o.items()} for i in range(4))

        l_mask_d = (mask_loss(o_x["mask"], x_mask, cfg)     # Eq. 2: rendered defects -> their mask
                    + mask_loss(o_b["mask"], zeros, cfg)    #        real defect-free images -> 0
                    + mask_loss(o_f["mask"], zeros, cfg))   #        I_syn -> 0
        l_cls_d = F.cross_entropy(o_x["cls"].float(), x_cls)                        # Eq. 4
        l_dom_d = (domain_loss(o_b["domain"], zeros, cfg)                           # Eq. 5: real -> 0
                   + domain_loss(o_f["domain"], m_soft, cfg))                       #        I_syn -> M
        if cfg.use_negatives:                                                       #        I_neg -> 0
            l_dom_d = l_dom_d + domain_loss(o_n["domain"], zeros, cfg, weight=defect_w)
        loss_d = cfg.lambda_mask * l_mask_d + cfg.lambda_cls * l_cls_d + cfg.lambda_domain * l_dom_d

        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        # ---------------- Generator (Eqs. 3, 4, 6 and diversity -> Eq. 8) ----------------
        set_requires_grad(D, False)
        with amp_ctx():
            o_f = D(syn, roi=m)
            l_mask_g = mask_loss(o_f["mask"], m, cfg)                               # Eq. 3
            l_cls_g = F.cross_entropy(o_f["cls"].float(), c)                        # L_cls^G
            l_dom_g = domain_loss(o_f["domain"], zeros, cfg, weight=defect_w)       # Eq. 6
            loss_g = cfg.lambda_mask * l_mask_g + cfg.lambda_cls * l_cls_g + cfg.lambda_domain * l_dom_g
            l_div = torch.zeros((), device=dev)
            if cfg.lambda_div > 0:
                z2 = torch.randn_like(z)
                l_div = diversity_loss(fake, G(bg, m, z2, c), z, z2, m)
                loss_g = loss_g + cfg.lambda_div * l_div

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()

        if step % cfg.log_every == 0:
            # dom_syn / dom_neg: domain head's "synthetic" probability inside the defect region
            print(f"[{step:>6}] D {loss_d.item():.3f} (mask {l_mask_d.item():.3f} cls {l_cls_d.item():.3f} "
                  f"dom {l_dom_d.item():.3f}) | G {loss_g.item():.3f} (mask {l_mask_g.item():.3f} "
                  f"cls {l_cls_g.item():.3f} dom {l_dom_g.item():.3f} div {l_div.item():.3f}) | "
                  f"dom_syn {inside_prob(o['domain'].chunk(4)[2], m):.2f} "
                  f"dom_neg {inside_prob(o_n['domain'], m):.2f}")
        if step % cfg.sample_every == 0 or step == cfg.steps - 1:
            save_samples(G, fixed, cfg, out / "samples" / f"step_{step:06d}.png")
        if (step + 1) % cfg.ckpt_every == 0 or step == cfg.steps - 1:
            save_ckpt(step + 1)
        if (step + 1) % cfg.snapshot_every == 0 or step == cfg.steps - 1:
            torch.save({"G": G.state_dict(), "step": step + 1, "cfg": asdict(cfg)},
                       out / f"defect_gan_G_step{step + 1:06d}.pt")
    print(f"Done. Checkpoint: {ckpt_path}")


# =====================================================================================
# Generation
# =====================================================================================
ARCH_KEYS = ("channels", "z_dim", "emb_dim", "g_base", "image_size", "feather_sigma",
             "upsample_mode", "residual_scale")


def load_generator(cfg, ckpt_path=None):
    """Load G from a full checkpoint or a G-only snapshot; architecture settings come from the file."""
    dev = torch.device(cfg.device)
    ckpt_path = Path(ckpt_path or cfg.gen_ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint at {ckpt_path}")
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    saved = ck["cfg"]
    if saved.get("match_noise"):
        raise ValueError("checkpoint was trained with match_noise=True, which this release does not support")
    arch = {k: saved[k] for k in ARCH_KEYS if k in saved}
    cfg = Config(**{**asdict(cfg), **arch, "classes": tuple(saved["classes"])})
    G = Generator(cfg).to(dev).eval()
    G.load_state_dict(ck["G"])
    print(f"Loaded generator from {ckpt_path} (trained {ck['step']} steps)")
    return G, cfg, dev, ck["step"]


@torch.no_grad()
def generate(cfg):
    """The synthetic dataset: <gen_out>/<class>/x (images) and y (masks), n_generate / num_classes each."""
    G, cfg, dev, _ = load_generator(cfg)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    check_layout(cfg)
    print("Dataset:")
    defect_ds, bg_ds = DefectDataset(cfg), BackgroundDataset(cfg)
    by_class = {k: [i for i, it in enumerate(defect_ds.items) if it[2] == k] for k in range(cfg.num_classes)}

    per_class = cfg.n_generate // cfg.num_classes
    mask_rng = np.random.default_rng(cfg.seed + 1)
    print(f"Masks: {cfg.mask_source}")
    for label, name in enumerate(cfg.classes):
        xdir, ydir = Path(cfg.gen_out) / name / "x", Path(cfg.gen_out) / name / "y"
        xdir.mkdir(parents=True, exist_ok=True)
        ydir.mkdir(parents=True, exist_ok=True)
        done = 0
        while done < per_class:
            n = min(cfg.batch_size, per_class - done)
            bg = torch.stack([bg_ds[random.randrange(len(bg_ds))] for _ in range(n)]).to(dev)
            m = torch.stack([defect_ds[random.choice(by_class[label])][1] for _ in range(n)])
            m = maybe_procedural(m, torch.full((n,), label), cfg, cfg.mask_source, mask_rng).to(dev)
            c = torch.full((n,), label, device=dev, dtype=torch.long)
            z = torch.randn(n, cfg.z_dim, device=dev)
            syn = blend(G(bg, m, z, c), bg, feather(m, cfg.feather_sigma))
            for j in range(n):
                fname = f"syn_{name}_{done + j:05d}.png"
                save_gray(syn[j] * 0.5 + 0.5, xdir / fname)
                save_gray(m[j], ydir / fname)
            done += n
        print(f"  {name}: wrote {done} images to {xdir.parent}")
    print(f"Done. Synthetic dataset: {cfg.gen_out}")


@torch.no_grad()
def demo(cfg, bg_dir):
    """A few generated examples per class from a folder of defect-free images, with procedural masks.
    Needs only the checkpoint and the images; no rendered data."""
    G, cfg, dev, _ = load_generator(cfg)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    bg_ds = BackgroundDataset(cfg, folder=bg_dir)
    out = Path(cfg.gen_out)
    rows = []
    for label, name in enumerate(cfg.classes):
        (out / name / "x").mkdir(parents=True, exist_ok=True)
        (out / name / "y").mkdir(parents=True, exist_ok=True)
        for j in range(cfg.demo_per_class):
            bg = bg_ds[j % len(bg_ds)][None].to(dev)
            m = procedural_mask(cfg, name, rng)[None].to(dev)
            z = torch.randn(1, cfg.z_dim, device=dev)
            syn = blend(G(bg, m, z, torch.tensor([label], device=dev)), bg, feather(m, cfg.feather_sigma))
            save_gray(syn[0] * 0.5 + 0.5, out / name / "x" / f"demo_{name}_{j}.png")
            save_gray(m[0], out / name / "y" / f"demo_{name}_{j}.png")
            rows += [bg[0], m[0] * 2 - 1, syn[0]]
    save_image(torch.stack(rows) * 0.5 + 0.5, out / "demo_grid.png", nrow=3, padding=2, pad_value=1.0)
    print(f"Saved {cfg.demo_per_class} examples per class to {out} (seed {cfg.seed}; "
          f"demo_grid.png columns: background | mask | synthesized)")


@torch.no_grad()
def class_check(cfg, n_rows=8):
    """Grid: each row uses the same background, mask and z; columns = the classes."""
    G, cfg, dev, step = load_generator(cfg)
    check_layout(cfg)
    defect_ds, bg_ds = DefectDataset(cfg), BackgroundDataset(cfg)
    rng = random.Random(0)
    random.seed(0)
    torch.manual_seed(0)
    rows = []
    for _ in range(n_rows):
        bg = bg_ds[rng.randrange(len(bg_ds))][None].to(dev)
        m = defect_ds[rng.randrange(len(defect_ds))][1][None].to(dev)
        z = torch.randn(1, cfg.z_dim, device=dev)
        for c in range(cfg.num_classes):
            rows.append(blend(G(bg, m, z, torch.tensor([c], device=dev)), bg, feather(m, cfg.feather_sigma)))
    path = Path(cfg.out_dir) / f"class_check_step{step:06d}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat(rows) * 0.5 + 0.5, path, nrow=cfg.num_classes)
    print(f"Saved {path}  (columns: {' | '.join(cfg.classes)})")


def mask_preview(cfg, n_show=8, n_stats=2000):
    """Example procedural masks per class and the distribution of their relative size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(cfg.num_classes, n_show + 1, figsize=(1.6 * (n_show + 1) + 2, 1.9 * cfg.num_classes),
                             squeeze=False, gridspec_kw={"width_ratios": [1] * n_show + [2.2]})
    print(f"\n{'class':<9}{'median rel. size':>18}{'p5 - p95':>22}")
    for r, name in enumerate(cfg.classes):
        for j in range(n_show):
            axes[r, j].imshow(procedural_mask(cfg, name, rng)[0], cmap="gray", interpolation="nearest")
            axes[r, j].axis("off")
        axes[r, 0].set_title(name, loc="left", fontsize=9)
        sizes = np.array([procedural_mask(cfg, name, rng).mean().item() for _ in range(n_stats)])
        ax = axes[r, -1]
        ax.boxplot([sizes], widths=0.6, medianprops=dict(color="red"), flierprops=dict(markersize=2))
        ax.set_yscale("log")
        ax.set_ylabel("relative size", fontsize=8)
        ax.tick_params(labelsize=7)
        print(f"{name:<9}{np.median(sizes):>18.2e}"
              f"{f'{np.percentile(sizes, 5):.1e} - {np.percentile(sizes, 95):.1e}':>22}")
    fig.tight_layout()
    path = Path(cfg.out_dir) / "mask_preview.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")


# =====================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mode", choices=["train", "generate", "demo", "mask_preview", "check"], default=None)
    p.add_argument("--data", help="dataset root (see DATA LAYOUT)")
    p.add_argument("--out", help="training output folder (checkpoints, samples)")
    p.add_argument("--ckpt", help="generator checkpoint for generate / demo / check")
    p.add_argument("--gen-out", help="output folder for generate / demo")
    p.add_argument("--bg", default=str(ROOT / "samples" / "backgrounds"),
                   help="defect-free images for demo (default: samples/backgrounds)")
    p.add_argument("--n", type=int, help="number of images: generate = total, demo = per class")
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int, help="random seed (different seeds give different examples)")
    p.add_argument("--device")
    a = p.parse_args()

    cfg = Config()
    for arg, key in (("mode", "mode"), ("data", "data_root"), ("out", "out_dir"), ("ckpt", "gen_ckpt"),
                     ("gen_out", "gen_out"), ("steps", "steps"), ("device", "device"), ("seed", "seed")):
        if getattr(a, arg) is not None:
            setattr(cfg, key, getattr(a, arg))
    if a.n is not None:
        setattr(cfg, "demo_per_class" if cfg.mode == "demo" else "n_generate", a.n)

    if cfg.mode == "train":
        train(cfg)
    elif cfg.mode == "generate":
        generate(cfg)
    elif cfg.mode == "demo":
        demo(cfg, a.bg)
    elif cfg.mode == "mask_preview":
        mask_preview(cfg)
    elif cfg.mode == "check":
        class_check(cfg)


if __name__ == "__main__":
    main()