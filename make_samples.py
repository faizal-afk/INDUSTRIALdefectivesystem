"""Generates the illustrative 'Good' / 'Defect' sample images used by the dashboard."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 360


def flange(defect):
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:S, 0:S]
    base = 38 + 22 * np.sin(x / 41.0) + 14 * np.cos(y / 53.0) + rng.normal(0, 3, (S, S))
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    c = S // 2
    d.ellipse([c - 150, c - 150, c + 150, c + 150], fill=(150, 154, 160))
    d.ellipse([c - 138, c - 138, c + 138, c + 138], fill=(176, 180, 186))
    for r, col in ((146, (205, 209, 214)), (60, (92, 96, 102))):
        d.ellipse([c - r, c - r, c + r, c + r], outline=col, width=3)
    d.ellipse([c - 58, c - 58, c + 58, c + 58], fill=(28, 30, 34))
    d.ellipse([c - 50, c - 50, c + 50, c + 50], fill=(14, 15, 18))
    for dx, dy in ((0, -104), (104, 0), (0, 104), (-104, 0)):
        d.ellipse([c + dx - 17, c + dy - 17, c + dx + 17, c + dy + 17], fill=(30, 32, 36))
        d.ellipse([c + dx - 12, c + dy - 12, c + dx + 12, c + dy + 12], fill=(10, 10, 12))
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    if defect:
        d = ImageDraw.Draw(img)
        pts = [(c + 40, c + 20), (c + 62, c + 52), (c + 55, c + 78), (c + 84, c + 112)]
        d.line(pts, fill=(18, 18, 20), width=3)
        d.line([(c + 62, c + 52), (c + 86, c + 50)], fill=(24, 24, 26), width=2)
    return img


flange(False).save("app/static/img/sample_good.png")
flange(True).save("app/static/img/sample_defect.png")
