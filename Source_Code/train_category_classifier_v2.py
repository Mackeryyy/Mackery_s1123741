"""Train and evaluate the MVTec AD 15-class category classifier.

Training: only normal images in train/good.
Validation: deterministic stratified holdout from train/good.
Test: every image under test/<defect_type>/, including good and defective images.
Outputs: model checkpoint, epoch CSV, loss/accuracy plots, test report, confusion matrix.
"""
from pathlib import Path
import csv
import random
import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import models, transforms
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
except ImportError as exc:
    raise SystemExit("Install scikit-learn first: python -m pip install scikit-learn") from exc

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_DIR / "datasets" / "MVTecAD"
OUTPUT_DIR = PROJECT_DIR / "category_classifier_analysis"
MODEL_PATH = PROJECT_DIR / "models" / "category_classifier.pth"
CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SEED, BATCH_SIZE, EPOCHS, LR, IMAGE_SIZE = 42, 16, 12, 1e-3, 224

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

TRAIN_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class ImageListDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        return self.transform(im), label

def collect_train_samples():
    samples = []
    for label, category in enumerate(CATEGORIES):
        folder = DATASET_ROOT / category / "train" / "good"
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
        samples.extend((p, label) for p in files)
    return samples

def collect_test_samples():
    samples = []
    for label, category in enumerate(CATEGORIES):
        folder = DATASET_ROOT / category / "test"
        if not folder.exists():
            raise FileNotFoundError(f"Missing test folder: {folder}")
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
        samples.extend((p, label) for p in files)
    return samples

def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images, labels = images.cpu(), labels.cpu()
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)

def predict_all(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for images, labels in loader:
            pred = model(images.cpu()).argmax(1).cpu().numpy()
            ps.extend(pred.tolist())
            ys.extend(labels.numpy().tolist())
    return np.asarray(ys), np.asarray(ps)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_samples = collect_train_samples()
    by_class = {i: [] for i in range(len(CATEGORIES))}
    for idx, (_, label) in enumerate(train_samples):
        by_class[label].append(idx)
    train_idx, val_idx = [], []
    for label, indices in by_class.items():
        random.shuffle(indices)
        if len(indices) < 2:
            raise RuntimeError(f"Not enough training images for {CATEGORIES[label]}")
        n_val = max(1, round(len(indices) * 0.15))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])

    train_ds = ImageListDataset(train_samples, TRAIN_TF)
    val_ds = ImageListDataset(train_samples, EVAL_TF)
    test_samples = collect_test_samples()
    test_ds = ImageListDataset(test_samples, EVAL_TF)
    train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Training images: {len(train_idx)} | Validation images: {len(val_idx)} | Held-out test images: {len(test_samples)}")
    print("Validation contains normal train/good images only.")
    print("Held-out test includes all test defect folders and is the more important generalization check.")
    print("Loading pretrained ResNet-18...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(CATEGORIES))
    for p in model.parameters(): p.requires_grad = False
    for p in model.fc.parameters(): p.requires_grad = True
    model.cpu()
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()

    best_val_loss, best_state, best_epoch = float("inf"), None, 0
    rows, patience, no_improve = [], 4, 0
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(va_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        rows.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                     "train_accuracy": tr_acc, "val_accuracy": va_acc, "learning_rate": current_lr})
        print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | "
              f"train_acc={tr_acc:.2%} | val_acc={va_acc:.2%} | lr={current_lr:.2e}", flush=True)
        if va_loss < best_val_loss - 1e-4:
            best_val_loss, best_epoch, no_improve = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"Early stopping: validation loss did not improve for {patience} epochs.")
            break

    if best_state is None:
        raise RuntimeError("No best model state was produced.")
    model.load_state_dict(best_state)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "class_names": CATEGORIES,
                "architecture": "resnet18", "image_size": IMAGE_SIZE,
                "best_epoch": best_epoch, "best_validation_loss": best_val_loss}, MODEL_PATH)

    # Save epoch-by-epoch history for reporting.
    csv_path = OUTPUT_DIR / "training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)

    epochs = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [r["train_loss"] for r in rows], marker="o", label="Training loss")
    ax.plot(epochs, [r["val_loss"] for r in rows], marker="o", label="Validation loss")
    ax.set(title="Category Classifier: Loss by Epoch", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [100*r["train_accuracy"] for r in rows], marker="o", label="Training accuracy")
    ax.plot(epochs, [100*r["val_accuracy"] for r in rows], marker="o", label="Validation accuracy")
    ax.set(title="Category Classifier: Accuracy by Epoch", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 105))
    ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "accuracy_curve.png", dpi=160); plt.close(fig)

    y_true, y_pred = predict_all(model, test_loader)
    test_acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=list(range(len(CATEGORIES))),
                                   target_names=CATEGORIES, output_dict=True, zero_division=0)
    with (OUTPUT_DIR / "held_out_test_classification_report.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for name, values in report.items():
            if isinstance(values, dict):
                writer.writerow([name, values.get("precision"), values.get("recall"), values.get("f1-score"), values.get("support")])
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CATEGORIES))))
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set(title=f"Held-out MVTec Test Set Confusion Matrix (accuracy {test_acc:.2%})",
           xlabel="Predicted category", ylabel="True category")
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=90)
    ax.set_yticks(range(len(CATEGORIES)), CATEGORIES)
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "held_out_test_confusion_matrix.png", dpi=180); plt.close(fig)

    print("\nTRAINING SUMMARY")
    print(f"Best epoch (by validation loss): {best_epoch}/{len(rows)}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Held-out test accuracy (includes defective images): {test_acc:.2%}")
    print(f"Model saved: {MODEL_PATH}")
    print(f"Analysis files saved in: {OUTPUT_DIR}")
    print("Review per-class precision/recall/F1; overall accuracy alone is not enough.")

if __name__ == "__main__":
    main()
