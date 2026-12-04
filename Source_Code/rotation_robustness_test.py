"""Rotation robustness test for the INSPECTOR MVTec AD project.

Tests the ResNet-18 category classifier and each category's PatchCore model
at 0, 45, 90, 180 and 270 degrees. Does not change any trained model or app.py.

Run from the project root:
    python rotation_robustness_test.py

Outputs are written to rotation_robustness_results/.
Default: up to 2 images from each test subfolder per category.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv, random, gc
import numpy as np
import torch
from PIL import Image, ImageOps, ImageStat
from torchvision import models, transforms
from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore
from sklearn.metrics import roc_auc_score

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_DIR / "datasets" / "MVTecAD"
PATCHCORE_ROOT = PROJECT_DIR / "results" / "Patchcore" / "MVTecAD"
CLASSIFIER_PATH = PROJECT_DIR / "models" / "category_classifier.pth"
OUTPUT_DIR = PROJECT_DIR / "rotation_robustness_results"
CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
ANGLES = [0, 45, 90, 180, 270]
MAX_IMAGES_PER_FOLDER = 2
IMAGE_SIZE = (256, 256)
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SEED = 42
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS) if folder.exists() else []


def newest_checkpoint(category):
    folder = PATCHCORE_ROOT / category
    files = list(folder.glob("**/weights/lightning/model.ckpt")) if folder.exists() else []
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def rotate_image(image, angle):
    if angle % 360 == 0:
        return image.copy()
    fill = tuple(int(v) for v in ImageStat.Stat(image).mean[:3])
    return image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)


def load_classifier():
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(f"Missing classifier checkpoint: {CLASSIFIER_PATH}")
    ckpt = torch.load(CLASSIFIER_PATH, map_location="cpu", weights_only=False)
    names = ckpt["class_names"]
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    preprocess = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, names, preprocess


def predict_category(image, model, names, preprocess):
    x = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
    idx = int(torch.argmax(probs))
    return names[idx], float(probs[idx])


def make_patchcore():
    model = Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"],
                      pre_trained=True, num_neighbors=6,
                      coreset_sampling_ratio=0.1, precision="float32")
    return model, Engine(accelerator="cpu", devices=1)


def scalar(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().reshape(-1)[0])
    return float(np.asarray(value).reshape(-1)[0])


def auc_or_nan(labels, scores):
    return float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else float("nan")


def main():
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_ROOT}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    classifier, class_names, preprocess = load_classifier()

    samples = []
    for cat in CATEGORIES:
        test_root = DATASET_ROOT / cat / "test"
        if not test_root.exists():
            print(f"[SKIP] Missing test folder: {test_root}")
            continue
        for folder in sorted(x for x in test_root.iterdir() if x.is_dir()):
            files = list_images(folder)
            random.Random(f"{SEED}-{cat}-{folder.name}").shuffle(files)
            for path in files[:MAX_IMAGES_PER_FOLDER]:
                samples.append((cat, folder.name, path))
    if not samples:
        raise RuntimeError("No test images found.")

    print(f"Selected {len(samples)} source images; angles={ANGLES}.")
    print("PatchCore inference runs on CPU and may take a while.")
    records = []
    with TemporaryDirectory() as temp:
        temp = Path(temp)
        for cat in CATEGORIES:
            cat_samples = [s for s in samples if s[0] == cat]
            if not cat_samples:
                continue
            checkpoint = newest_checkpoint(cat)
            if checkpoint is None:
                print(f"[SKIP] No PatchCore checkpoint for {cat}")
                continue
            print(f"\n[{cat}] Loading PatchCore...")
            patch_model, engine = make_patchcore()
            for i, (_, folder_name, path) in enumerate(cat_samples):
                try:
                    with Image.open(path) as opened:
                        original = ImageOps.exif_transpose(opened).convert("RGB")
                except Exception as exc:
                    print(f"[SKIP] {path.name}: {exc}")
                    continue
                true_anomaly = int(folder_name.lower() != "good")
                for angle in ANGLES:
                    rotated = rotate_image(original, angle)
                    pred_cat, confidence = predict_category(rotated, classifier, class_names, preprocess)
                    image_path = temp / f"{cat}_{i}_{angle}.png"
                    rotated.save(image_path)
                    dataset = PredictDataset(path=image_path, image_size=IMAGE_SIZE)
                    try:
                        preds = engine.predict(model=patch_model, dataset=dataset,
                                               ckpt_path=str(checkpoint), return_predictions=True)
                    except Exception as exc:
                        print(f"[ERROR] {path.name} at {angle} degrees: {exc}")
                        continue
                    if not preds:
                        continue
                    pred = preds[0]
                    score = scalar(pred.pred_score)
                    pred_anomaly = int(scalar(pred.pred_label))
                    records.append({
                        "category": cat, "test_subfolder": folder_name,
                        "image_name": path.name, "angle_degrees": angle,
                        "classifier_prediction": pred_cat,
                        "classifier_confidence": confidence,
                        "category_correct": int(pred_cat == cat),
                        "true_anomaly": true_anomaly,
                        "patchcore_score": score,
                        "patchcore_prediction_anomaly": pred_anomaly,
                        "patchcore_correct": int(pred_anomaly == true_anomaly),
                    })
                print(f"  {i + 1}/{len(cat_samples)} source images tested")
            del patch_model, engine
            gc.collect()

    if not records:
        raise RuntimeError("No predictions were generated. Check model checkpoints.")
    details_path = OUTPUT_DIR / "rotation_details.csv"
    with details_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)

    summary = []
    for angle in ANGLES:
        rows = [r for r in records if r["angle_degrees"] == angle]
        good = [r for r in rows if r["true_anomaly"] == 0]
        defects = [r for r in rows if r["true_anomaly"] == 1]
        summary.append({
            "angle_degrees": angle,
            "images_tested": len(rows),
            "category_accuracy_percent": 100 * np.mean([r["category_correct"] for r in rows]),
            "patchcore_image_AUROC": auc_or_nan([r["true_anomaly"] for r in rows], [r["patchcore_score"] for r in rows]),
            "normal_false_positive_rate_percent": 100 * np.mean([r["patchcore_prediction_anomaly"] == 1 for r in good]) if good else float("nan"),
            "defect_detection_rate_percent": 100 * np.mean([r["patchcore_prediction_anomaly"] == 1 for r in defects]) if defects else float("nan"),
            "patchcore_accuracy_percent": 100 * np.mean([r["patchcore_correct"] for r in rows]),
        })
    summary_path = OUTPUT_DIR / "rotation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    report_path = OUTPUT_DIR / "rotation_summary.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("MVTec AD rotation robustness experiment\n")
        f.write(f"Sample limit per test subfolder: {MAX_IMAGES_PER_FOLDER}\nAngles: {ANGLES}\n\n")
        f.write("Sampled diagnostic results only; not a full benchmark.\n")
        f.write("Fixed-canvas rotation uses mean-color corner fill, which may affect anomaly scores.\n")
        f.write("Do not interpret this as proof of arbitrary-angle invariance.\n\n")
        for r in summary:
            auc = f"{r['patchcore_image_AUROC']:.4f}" if np.isfinite(r["patchcore_image_AUROC"]) else "N/A"
            f.write(f"{r['angle_degrees']:>3} deg | category accuracy={r['category_accuracy_percent']:.2f}% | PatchCore AUROC={auc} | normal FPR={r['normal_false_positive_rate_percent']:.2f}% | defect detection={r['defect_detection_rate_percent']:.2f}%\n")
    print("\nROTATION TEST COMPLETE")
    print(f"Details: {details_path}\nSummary: {summary_path}\nReport: {report_path}")
    for r in summary:
        auc = f"{r['patchcore_image_AUROC']:.4f}" if np.isfinite(r['patchcore_image_AUROC']) else "N/A"
        print(f"{r['angle_degrees']:>3}° | category acc {r['category_accuracy_percent']:.1f}% | PatchCore AUROC {auc} | normal false positives {r['normal_false_positive_rate_percent']:.1f}% | defect detection {r['defect_detection_rate_percent']:.1f}%")

if __name__ == "__main__":
    main()
