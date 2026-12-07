import argparse, json
from pathlib import Path
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from app.inference import DefectPredictor

EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/bottle", help="MVTec category folder")
    args = parser.parse_args()
    predictor = DefectPredictor()
    if not predictor.ready:
        raise SystemExit("Train the model first: python train.py --data_dir data/bottle")
    y_true, y_pred = [], []
    test_dir = Path(args.data_dir) / "test"
    for class_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        label = 0 if class_dir.name == "good" else 1
        for image in class_dir.rglob("*"):
            if image.suffix.lower() not in EXTS:
                continue
            result = predictor.predict(image)
            y_true.append(label)
            y_pred.append(1 if result["defective"] else 0)
    print("Confusion matrix [normal, defect]:")
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=["normal", "defect"], zero_division=0))

    # Saved so the dashboard cards (Accuracy / Precision / Recall / F1) show real numbers.
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "samples": len(y_true),
        "category": Path(args.data_dir).name,
    }
    Path("models").mkdir(exist_ok=True)
    Path("models/metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved models/metrics.json - refresh the dashboard to see the metrics.")


if __name__ == "__main__":
    main()
