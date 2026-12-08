# Smart Helmet Detection using YOLOv8

Milestone 2 prototype for object detection of motorcycle riders **with helmets**, riders **without helmets**, and **licence plates** using a fine-tuned Ultralytics YOLOv8n model.

## Results (held-out test set)

Evaluation on **154 test images / 237 annotated objects** using the standard Ultralytics evaluation settings:

| Metric | Value |
|---|---:|
| Precision | 0.7801 |
| Recall | 0.7410 |
| mAP@0.50 | 0.7967 |
| mAP@0.50:0.95 | 0.4836 |

Class-specific mAP@0.50: With Helmet **0.779**, Without Helmet **0.711**, licence **0.900**. These metrics reflect object detection, **not classification accuracy**.

## Project map

- [`src/helmet_detection/README.md`](src/helmet_detection/README.md) — a beginner-friendly guide to the Python inference script and FastAPI server.
- [`notebooks/README.md`](notebooks/README.md) — a guided explanation of the training notebook and its steps.
- [`config/README.md`](config/README.md) — how the YOLO dataset configuration file works.
- [`weights/README.md`](weights/README.md) — what the trained checkpoint is and how the project uses it.
- [`results/README.md`](results/README.md) — how to read evaluation results and a prioritized model-improvement plan.
- `src/helmet_detection/inference.py` — command-line image inference.
- `src/helmet_detection/api.py` — HTTP API for a separately maintained React frontend.
- `weights/best.pt` — fine-tuned YOLO model weights.
- `notebooks/Helmet_Detection_Milestone_2.ipynb` — data exploration, cleaning, training, evaluation, and examples.
- `results/` — training graphs, evaluation figures, sample predictions, and training history.
- `config/data.example.yaml` — portable dataset path template.
- `media/` — example images for local inference.
- `runs/inference/` — default output directory for annotated images.
- `pyproject.toml` and `uv.lock` — Python dependencies and their resolved versions, managed with `uv`.
- The React frontend lives in a separate repository; this repository contains only the Python API.

## Dataset and preprocessing

Roboflow **Helmet Detection v6 balanced dataset**, distributed in YOLOv8 annotation format. The exported dataset's `data.yaml` lists a Roboflow project and licensing information; preserve and credit those details when redistributing. Original: **1,533 images**, split into 1,070 training, 309 validation, 154 testing images. Cleaning removed **one exact duplicate validation image**, yielding **1,532 images**, 2,501 valid annotations, and 9 empty/background label files. Bounding boxes were clipped to valid image coordinates and reformatted; the audit script rewrote all 2,502 original annotation lines (this is **not** a count of 2,502 incorrect labels). Image resizing/normalisation and augmentation were handled by the Ultralytics training pipeline.

**Dataset images are not included in this repository.** Obtain the original YOLOv8-export dataset from the relevant Roboflow project and attach it as a Kaggle input. The notebook was developed on Kaggle and references its original absolute path (`/kaggle/input/datasets/sadiiamjad/helmet-detection-v6-balanced-dataset-yolov8`); replace that path if your attachment differs. For local execution, update the paths in the notebook and the provided YAML template.

## Run on Kaggle

1. Create a Kaggle notebook, attach the YOLOv8 dataset, and enable a GPU (Tesla T4 used for this experiment) and internet access for package installation.
2. If `uv` is available in the Kaggle environment, install notebook dependencies with `uv pip install --system -r requirements.txt`. This installs into the notebook's Python environment; `uv sync` is for the local project setup below.
3. Open `notebooks/Helmet_Detection_Milestone_2.ipynb` and execute cells in order. **Review the dataset path before running.**
4. The notebook makes a working copy under `/kaggle/working/helmet_dataset`, validates and cleans labels, creates `/kaggle/working/helmet_data.yaml`, and trains YOLOv8n.
5. Training configuration: **30 epochs**, **640 px**, **batch 16**, **AdamW**, **lr0=0.001**, GPU 0, with geometric and mosaic augmentation. Checkpoints are written to `/kaggle/working/helmet_runs/yolov8n_baseline/weights/`.
6. The notebook evaluates the best checkpoint on the held-out test set and generates predictions and graphs. Alternatively, use `weights/best.pt` for inference without retraining.

**Caution:** The notebook is a record of the original experiment, not a fully portable one-click script. Some cells modify the working dataset, and rerunning them with a pre-existing working directory can change outcomes. For a clean reproduction, start in a fresh Kaggle session, verify your dataset source, and run in order. Do not use test results to tune the baseline retrospectively.

## Run image inference locally

From the repository root, install the locked dependencies with `uv`, then run
prediction on an image:

The local project currently declares Python **3.14 or newer** in
`pyproject.toml`. Make sure `uv` can use a compatible Python version.

```bash
uv sync
uv run python src/helmet_detection/inference.py --source media/helmet.jpg
```

Pass the path to your own image after `--source` if it is not
`media/helmet.jpg`. Add `--show` if you want to open the result in a desktop
window. The image is also saved to `runs/inference/`.

The script uses `weights/best.pt` by default, reads class labels from the
checkpoint, and saves an annotated image to
`runs/inference/helmet_predictions.jpg`. Omit `--show` for headless use. Use
`--hide-labels` to hide the labels on the image; labels are shown by default.
Use `--model`, `--output-dir`, `--conf`, and `--imgsz` to override the defaults.
The trained model detects **With Helmet**, **Without Helmet**, and **licence**
objects.

## Run the API

The API loads `weights/best.pt` when it starts. Run it from the repository root:

```bash
uv sync
uv run uvicorn helmet_detection.api:app --app-dir src --reload
```

Open `http://127.0.0.1:8000/docs` to try the interactive API page, or send an
image to `POST /api/predict`. The API returns detection names, confidence
scores, pixel-coordinate boxes, and a base64-encoded annotated image.
`GET /api/health` is a simple health check.

For local development, the API permits the default Vite origins
`http://localhost:5173` and `http://127.0.0.1:5173`. When your frontend is
hosted elsewhere, set `HELMET_CORS_ORIGINS` to a comma-separated list of the
exact frontend origins. Configure the frontend to call the API's
`/api/predict` endpoint; the frontend source code is maintained in its own
repository and is not included here.

## Limitations

Helmet/no-helmet predictions are less reliable than licence-plate detection on this dataset, and some source annotations/images may be noisy or outside motorcycle-road scenes. Model outputs are for an academic prototype and should not be used as sole evidence of traffic violations.

## Milestone 2 coverage

Dataset exploration and class distribution; label validation and duplicate checks; cleaned train/validation/test partitions; YOLOv8n baseline training; precision/recall/mAP evaluation; confusion matrix and prediction demonstrations.
