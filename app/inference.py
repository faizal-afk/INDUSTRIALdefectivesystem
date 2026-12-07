from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
import torch.nn.functional as F
from torchvision import transforms
from .model import ConvAutoencoder
from .analysis import summarize, locate_defect

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "best_model.pth"
CONFIG_PATH = BASE_DIR / "models" / "config.json"
IMAGE_SIZE = 256


class DefectPredictor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ConvAutoencoder().to(self.device)
        self.ready = False
        self.image_threshold = 0.025
        self.pixel_threshold = 0.04
        self.config = {}
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
        ])
        if MODEL_PATH.exists():
            checkpoint = torch.load(MODEL_PATH, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            if CONFIG_PATH.exists():
                self.config = json.loads(CONFIG_PATH.read_text())
                self.image_threshold = float(self.config.get("image_threshold", self.image_threshold))
                self.pixel_threshold = float(self.config.get("pixel_threshold", self.pixel_threshold))
            self.model.eval()
            self.ready = True

    def anomaly_map(self, image):
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            reconstruction = self.model(tensor)
            amap = torch.mean(torch.abs(tensor - reconstruction), dim=1, keepdim=True)
            amap = F.interpolate(amap, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        return amap[0, 0].cpu().numpy()

    def predict(self, image_path):
        if not self.ready:
            raise RuntimeError(
                "No trained model found. Train the model first using: "
                "python train.py --data_dir data/bottle"
            )
        image = Image.open(image_path).convert("RGB")
        return build_result(image, self.anomaly_map(image), self.image_threshold,
                            self.pixel_threshold, str(self.device))


def build_result(image, anomaly_map, image_threshold, pixel_threshold, device="cpu"):
    """Create score, label, bbox, heatmap and overlay from an anomaly map."""
    flat = np.sort(anomaly_map.reshape(-1))
    score = float(np.mean(flat[-max(1, int(anomaly_map.size * 0.01)):]))
    mask = anomaly_map > pixel_threshold
    defective = score > image_threshold
    stats = summarize(score, image_threshold)

    # Smooth heatmap (jet colours) blended over the product image.
    from matplotlib import colormaps
    smooth = ndi.gaussian_filter(anomaly_map, sigma=4)
    heat = np.clip(smooth / max(pixel_threshold * 2.5, 1e-6), 0, 1)
    heat_rgb = (colormaps["jet"](heat)[:, :, :3] * 255).astype(np.uint8)
    base = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32)
    alpha = (0.25 + 0.55 * heat)[:, :, None]
    overlay = np.clip((1 - alpha) * base + alpha * heat_rgb, 0, 255).astype(np.uint8)

    found = locate_defect(mask) if defective else None
    return {
        "prediction": "DEFECT DETECTED" if defective else "NORMAL PRODUCT",
        "defective": bool(defective),
        "score": score,
        "threshold": float(image_threshold),
        "anomaly_score": stats["norm"],
        "confidence": stats["confidence"],
        "defect_type": (found["type"] if found else "Anomaly") if defective else None,
        "bbox": found["bbox"] if found else None,
        "heatmap": Image.fromarray(heat_rgb),
        "overlay": Image.fromarray(overlay),
        "original": image.resize((IMAGE_SIZE, IMAGE_SIZE)),
        "device": device,
    }
