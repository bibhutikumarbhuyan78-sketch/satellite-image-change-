import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import build_model                 # change to your model file if different
from intensity import compute_region_intensity

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COLORS = {1: (255, 255, 0), 2: (255, 165, 0), 3: (255, 0, 0)}     # small, medium, big
NAMES = {1: "small", 2: "medium", 3: "big"}

HERE = os.path.dirname(os.path.abspath(__file__))   # works from any folder
_stats = np.load(os.path.join(HERE, "train_mean_std.npz"))
MEAN, STD = _stats["mean"], _stats["std"]

_model = build_model({"num_classes": 2, "pretrained": False})
_ckpt = torch.load(os.path.join(HERE, "best_model.pth"), map_location=DEVICE)
if isinstance(_ckpt, dict):          # some training scripts save {"model_state_dict": weights, ...}
    for _k in ("model_state_dict", "state_dict", "model"):
        if _k in _ckpt:
            _ckpt = _ckpt[_k]
            break
_model.load_state_dict(_ckpt)
_model.to(DEVICE).eval()


def _to_tensor(img):
    arr = (np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()


@torch.no_grad()
def _predict_probs(a, b, tile=256, stride=128):
    """Change probability map (H, W). Whole image if small, else overlapping tiles averaged."""
    _, _, H, W = a.shape
    if max(H, W) <= 512 or min(H, W) < tile:
        ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
        pad = lambda x: F.pad(x, (0, pw, 0, ph), mode="reflect")
        p = torch.softmax(_model(pad(a).to(DEVICE), pad(b).to(DEVICE)), 1)[:, 1]
        return p[0, :H, :W].cpu()

    ph, pw = (stride - (H - tile) % stride) % stride, (stride - (W - tile) % stride) % stride
    a, b = F.pad(a, (0, pw, 0, ph), mode="reflect"), F.pad(b, (0, pw, 0, ph), mode="reflect")
    Hp, Wp = a.shape[-2:]
    acc, cnt = torch.zeros(Hp, Wp), torch.zeros(Hp, Wp)
    for i in range(0, Hp - tile + 1, stride):
        for j in range(0, Wp - tile + 1, stride):
            ta, tb = a[..., i:i + tile, j:j + tile].to(DEVICE), b[..., i:i + tile, j:j + tile].to(DEVICE)
            acc[i:i + tile, j:j + tile] += torch.softmax(_model(ta, tb), 1)[0, 1].cpu()
            cnt[i:i + tile, j:j + tile] += 1
    return (acc / cnt.clamp(min=1))[:H, :W]


def run(img_a, img_b, threshold=0.5, low_pct=33, high_pct=66, min_pixels=20):
    img_b = img_b.resize(img_a.size, Image.BILINEAR)           # both dates must have the same size
    a, b = _to_tensor(img_a), _to_tensor(img_b)

    prob = _predict_probs(a, b)
    binary = (prob > threshold).long().unsqueeze(0)             # (1, H, W)
    inten = compute_region_intensity(binary, low_pct, high_pct, min_pixels=min_pixels)[0].numpy()

    # visual outputs
    mask_img = Image.fromarray(((binary[0].numpy()) * 255).astype(np.uint8))
    color = np.zeros((*inten.shape, 3), dtype=np.uint8)
    for k, c in COLORS.items():
        color[inten == k] = c
    base = np.asarray(img_b.convert("RGB"), dtype=np.float32)
    overlay = base.copy()
    m = inten > 0
    overlay[m] = 0.5 * base[m] + 0.5 * color[m]
    overlay_img = Image.fromarray(overlay.astype(np.uint8))

    # summary (one class per connected region)
    from scipy import ndimage
    lab, n = ndimage.label(inten > 0)
    counts = {NAMES[k]: 0 for k in COLORS}
    for r in range(1, n + 1):
        k = int(inten[lab == r][0])
        counts[NAMES[k]] += 1
    pct = 100.0 * (inten > 0).mean()
    summary = (f"Changed area: {pct:.2f}% of the image\n"
               f"Regions -> small: {counts['small']}, medium: {counts['medium']}, big: {counts['big']}")
    return mask_img, Image.fromarray(color), overlay_img, summary
