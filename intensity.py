import numpy as np
import torch
from scipy import ndimage

MIN_PIXELS = 20      # regions smaller than this are treated as noise and removed


def compute_region_intensity(change_mask, low_pct=33.0, high_pct=66.0, min_pixels=MIN_PIXELS):
    """
    One class per connected change region, based on its area.
    The thresholds are computed PER IMAGE from the areas of that image's own regions.
    change_mask: (B,H,W) tensor {0,1}
    Returns (B,H,W) long: 0=no-change, 1=small, 2=medium, 3=big
    """
    masks = change_mask.cpu().numpy().astype(bool)
    out = np.zeros(masks.shape, dtype=np.int64)

    for i in range(masks.shape[0]):
        lab, n = ndimage.label(masks[i])
        if n == 0:
            continue
        ids = np.arange(1, n + 1)
        area = ndimage.sum(masks[i], lab, ids)
        keep = area >= min_pixels
        if not keep.any():
            continue

        # thresholds from THIS image's region areas
        lo, hi = np.percentile(area[keep], [low_pct, high_pct])

        cls = np.where(area <= lo, 1, np.where(area <= hi, 2, 3))
        cls[~keep] = 0
        lut = np.zeros(n + 1, dtype=np.int64)
        lut[1:] = cls
        out[i] = lut[lab]                      # the whole region gets ONE class

    return torch.from_numpy(out).to(change_mask.device)


@torch.no_grad()
def predict_binary_and_intensity(model, img_a, img_b, low_pct=33.0, high_pct=66.0):
    """Same name and arguments as before, so train.py and test.py need no change."""
    logits = model(img_a, img_b)
    binary_pred = torch.argmax(logits, dim=1)
    intensity_pred = compute_region_intensity(binary_pred, low_pct, high_pct)
    return binary_pred, intensity_pred
