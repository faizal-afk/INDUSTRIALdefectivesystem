"""Pure NumPy/SciPy post-processing of an anomaly map (no PyTorch needed)."""
import numpy as np
from scipy import ndimage as ndi


def summarize(score, image_threshold):
    """Turn the raw image score into display-friendly numbers.

    ratio  = score / threshold          (>1 means defective)
    norm   = ratio / (1 + ratio)        (0..1, 0.5 == decision boundary)
    confidence = how far the score is from the decision boundary (0.5..0.99)
    """
    ratio = score / max(image_threshold, 1e-9)
    norm = ratio / (1.0 + ratio)
    if ratio >= 1:
        conf = 0.5 + 0.5 * (1 - np.exp(-(ratio - 1) * 2.0))
    else:
        conf = 0.5 + 0.5 * (1 - np.exp(-(1 - ratio) * 3.0))
    return {"ratio": float(ratio), "norm": float(norm), "confidence": float(min(conf, 0.99))}


def locate_defect(mask, min_pixels=12):
    """Return bbox (x, y, w, h normalised 0..1), the region area ratio and a
    shape-based defect-type guess for the largest connected anomalous region."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    mask = ndi.binary_opening(mask, iterations=1) if mask.sum() > 200 else mask
    labels, n = ndi.label(mask)
    if n == 0:
        return None
    sizes = ndi.sum(mask, labels, index=range(1, n + 1))
    best = int(np.argmax(sizes)) + 1
    if sizes[best - 1] < min_pixels:
        return None
    ys, xs = np.where(labels == best)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    # pad the box slightly so the outline does not touch the defect
    pad = 4
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    area = float(sizes[best - 1])
    fill = area / max(bw * bh, 1)
    # elongation from the principal axes of the region (works for diagonal cracks too)
    ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]).astype(float))) if len(xs) > 2 else np.array([1.0, 1.0])
    elong = float(np.sqrt(max(ev[-1], 1e-9) / max(ev[0], 1e-3)))
    return {
        "bbox": [x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h],
        "area_ratio": area / (h * w),
        "type": guess_type(elong, fill, area / (h * w)),
        "regions": int(n),
    }


def guess_type(elongation, fill, area_ratio):
    """Heuristic label from region shape. The autoencoder is anomaly-only (it
    is not trained on named defect classes), so this is an estimate."""
    if elongation >= 3.0 and fill < 0.55:
        return "Crack" if area_ratio > 0.002 else "Scratch"
    if elongation >= 2.2:
        return "Scratch"
    if area_ratio > 0.03:
        return "Large Damage"
    return "Surface Defect"
