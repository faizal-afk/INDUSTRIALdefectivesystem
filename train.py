import argparse, json, random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from app.model import ConvAutoencoder

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class NormalImageDataset(Dataset):
    def __init__(self, folder, size=256):
        self.paths = [p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS]
        if not self.paths:
            raise RuntimeError(f"No images found in {folder}. Check your dataset path.")
        self.transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)

def main():
    parser = argparse.ArgumentParser(description="Train a normal-only convolutional autoencoder.")
    parser.add_argument("--data_dir", default="data/bottle", help="MVTec category folder containing train/good")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--output_dir", default="models")
    args = parser.parse_args()

    data_path = Path(args.data_dir) / "train" / "good"
    dataset = NormalImageDataset(data_path, args.image_size)
    val_len = max(1, int(0.1 * len(dataset))) if len(dataset) > 5 else 0
    train_len = len(dataset) - val_len
    if val_len:
        train_ds, val_ds = random_split(dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42))
    else:
        train_ds, val_ds = dataset, dataset
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}; normal training images: {len(train_ds)}")
    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()
    best = float("inf")
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train(); running = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward(); optimizer.step()
            running += loss.item() * batch.size(0)
        train_loss = running / len(train_loader.dataset)
        model.eval(); val_total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                val_total += criterion(model(batch), batch).item() * batch.size(0)
        val_loss = val_total / len(val_loader.dataset)
        print(f"Epoch {epoch:03d}/{args.epochs} | train={train_loss:.5f} | val={val_loss:.5f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model_state_dict": model.state_dict(), "image_size": args.image_size}, output / "best_model.pth")

    # Calibrate image-level and pixel-level thresholds using held-out normal images.
    model.eval(); image_scores, pixel_values = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            err = torch.mean(torch.abs(model(batch) - batch), dim=1)
            for sample in err:
                image_scores.append(float(torch.quantile(sample.flatten(), 0.99).item()))
                pixel_values.append(sample.cpu().numpy().reshape(-1))
    image_threshold = float(np.quantile(image_scores, 0.99)) if image_scores else 0.025
    all_pixels = np.concatenate(pixel_values) if pixel_values else np.array([0.04])
    pixel_threshold = float(np.quantile(all_pixels, 0.995))
    config = {
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "image_size": args.image_size,
        "category": Path(args.data_dir).name,
        "best_validation_loss": best,
        "calibration": "99th percentile image score and 99.5th percentile normal pixel error",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2))
    print(f"\nSaved model to {output / 'best_model.pth'}")
    print(f"Saved thresholds to {output / 'config.json'}")
    print("Training finished. Copy the models/ folder with both files into your deployment repository.")

if __name__ == "__main__":
    main()
