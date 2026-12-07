# DefectAI — Industrial Defect Detection

A portfolio-ready anomaly inspection web app using a PyTorch convolutional autoencoder and Flask. The model is trained on **normal / defect-free product images only**. At inference time, reconstruction error is used to produce an anomaly score, heatmap and pixel mask.

> This is an educational prototype, not a certified industrial quality-control system. Thresholds and performance depend on the product category, lighting, camera setup and training data.

## 1. Project structure

```text
industrial_defect_detection/
├── app/
│   ├── __init__.py
│   ├── model.py
│   ├── inference.py
│   ├── analysis.py       # score, confidence, defect box + type
│   ├── history.py        # recent-inspection store (outputs/history.json)
│   ├── routes.py         # / , /api/predict , /api/history
│   ├── static/style.css  # neon / glow dashboard theme
│   ├── static/js/app.js
│   ├── static/img/       # Good / Defect sample images
│   └── templates/index.html
├── data/                 # Put the downloaded dataset here (not included)
├── models/               # Trained model and config are generated here
├── uploads/
├── outputs/
├── train.py
├── evaluate.py
├── run.py
├── requirements.txt
├── Procfile
└── render.yaml
```

## 2. Requirements

- Python 3.10 or 3.11 recommended
- PyCharm
- 8 GB RAM minimum; 16 GB recommended
- Internet connection for installing packages and downloading the dataset
- GPU is optional. CPU training works but may take longer.

## 3. Run in PyCharm (Windows)

1. Extract the ZIP.
2. Open PyCharm → **Open** → select the extracted `industrial_defect_detection` folder.
3. Open **Terminal** inside PyCharm.
4. Create a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```

   If `py -3.11` is unavailable, use `python -m venv .venv`.

5. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Download the MVTec AD dataset from:
   https://www.mvtec.com/company/research/datasets/mvtec-ad

7. For a first run, use the **bottle** category. Copy its folder into the project as:

   ```text
   data/
     bottle/
       train/
         good/
           image files...
       test/
         good/
         broken_large/
         broken_small/
       ground_truth/
         broken_large/
         broken_small/
   ```

   Keep the dataset's original directory names. Do not put defective images inside `train/good`.

8. Train the model:

   ```powershell
   python train.py --data_dir data/bottle --epochs 30 --batch_size 8
   ```

   If memory is limited, use `--batch_size 4`. Training creates:

   ```text
   models/best_model.pth
   models/config.json
   ```

9. Optional evaluation on the category's test folders:

   ```powershell
   python evaluate.py --data_dir data/bottle
   ```

10. Start the website:

    ```powershell
    python run.py
    ```

11. Open http://127.0.0.1:5000 in your browser, upload a product image and run the inspection.

### Important

The ZIP intentionally does not include the MVTec dataset or trained weights. Dataset redistribution may be restricted, and a model needs to be trained for the selected product category. The website will display a clear message until `models/best_model.pth` and `models/config.json` exist.

## 4. How the model works

1. Train a convolutional autoencoder using normal product images.
2. The network learns to reconstruct the normal appearance.
3. At inference, compute the absolute pixel-wise difference between the input and reconstruction.
4. Aggregate the highest-error pixels into an image anomaly score.
5. Compare the score with a threshold calibrated on held-out normal images.
6. Render the anomaly heatmap, overlay and thresholded mask.

This baseline is an anomaly-localization approach; it does not learn named defect classes. It can miss subtle defects or flag harmless changes in lighting, orientation or background. Evaluate it on held-out test images before making claims about accuracy.

## 5. Deploy on Render

### Before deploying

1. Train locally and confirm the web app works.
2. Ensure these files exist:
   - `models/best_model.pth`
   - `models/config.json`
3. Commit the trained model files to your Git repository if their size fits your Git hosting limits. If they are too large, use Git LFS or external model storage and add a download step to the build process.
4. Do not commit private data, API keys or the original dataset.

### Push to GitHub

```powershell
git init
git add .
git commit -m "Initial industrial defect detection project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/industrial-defect-detection.git
git push -u origin main
```

Create a GitHub repository first and replace `YOUR_USERNAME` with your GitHub username.

### Render

1. Sign in at https://render.com
2. Select **New → Web Service**.
3. Connect your GitHub repository.
4. Render detects `render.yaml`, or enter:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn run:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120`
5. Deploy and open the generated URL.

**Deployment notes:** The service needs the trained weights available at startup. Render's free instances may have memory, CPU and ephemeral-filesystem limits; PyTorch model loading may exceed the smallest instance. Use a suitable instance or external model storage. Files uploaded to the running service are temporary unless persistent storage is configured.

## 6. Common issues

- **`python` not found:** install Python 3.10/3.11 and enable “Add Python to PATH”.
- **Torch install issue:** use the official PyTorch selector at https://pytorch.org/get-started/locally/ to choose the correct CPU/CUDA command, then install the remaining requirements.
- **No images found:** confirm the path is exactly `data/bottle/train/good`.
- **Model not trained:** run the training command and verify both model files exist.
- **Out of memory:** reduce batch size to 4 or 2.
- **Render memory issue:** use a larger instance or optimize/serve the model separately.

## 7. Suggested next improvements

- Compare with pretrained feature-based methods such as PaDiM or PatchCore.
- Add segmentation metrics (pixel AUROC, PRO) and image-level AUROC.
- Add a category selector and calibration workflow.
- Store inspection history in a database.
- Add authentication and role-based access before production use.

## 8. Dashboard notes

- The single-page dashboard (Home, Detection, Analytics, History, About) is served from `app/templates/index.html`.
- **Accuracy / Precision / Recall / F1 cards** show real values after you run `python evaluate.py --data_dir data/bottle`, which writes `models/metrics.json`. Until then they show "—".
- **Confidence** is derived from how far the anomaly score is from the calibrated threshold. **Anomaly score** is `ratio/(1+ratio)` where `ratio = score/threshold` (0.5 = decision boundary).
- **Defect type** (Crack / Scratch / Surface Defect) is a shape-based estimate of the highlighted region, because the autoencoder is not trained on named defect classes.
- Sample images in the "Sample Classes" card are illustrative drawings generated by `make_samples.py`, not MVTec images.
<img width="941" height="497" alt="image" src="https://github.com/user-attachments/assets/d1e2ebf3-ecd8-4bc0-ac5f-aa93ecc92cbb" />
