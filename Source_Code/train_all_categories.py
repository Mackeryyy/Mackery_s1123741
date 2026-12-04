
from pathlib import Path
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore

# All 15 MVTec AD categories
CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]

DATASET_ROOT = Path("./datasets/MVTecAD")
RESULTS_ROOT = Path("./results")

def find_checkpoint(category):
    """Find an existing PatchCore checkpoint for this category."""
    category_results = (
        RESULTS_ROOT / "Patchcore" / "MVTecAD" / category
    )

    checkpoints = list(category_results.glob(
        "**/weights/lightning/model.ckpt"
    ))

    if checkpoints:
        return max(checkpoints, key=lambda p: p.stat().st_mtime)

    return None


def train_category(category):
    print("\n" + "=" * 60)
    print(f"Training category: {category}")
    print("=" * 60)

    # Check whether this category has already been trained
    existing_checkpoint = find_checkpoint(category)

    if existing_checkpoint:
        print(f"Already trained. Skipping: {existing_checkpoint}")
        return True

    # Check dataset folder
    category_path = DATASET_ROOT / category

    if not category_path.exists():
        print(f"Dataset folder not found: {category_path}")
        return False

    # Load dataset
    datamodule = MVTecAD(
        root=str(DATASET_ROOT),
        category=category,
        train_batch_size=4,
        eval_batch_size=4,
        num_workers=0,
    )

    # Create PatchCore model
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=True,
        num_neighbors=6,
        coreset_sampling_ratio=0.1,
        precision="float32",
    )

    # CPU training
    engine = Engine(
        default_root_dir=str(RESULTS_ROOT),
        accelerator="cpu",
        devices=1,
        max_epochs=1,
    )

    # Train model
    engine.fit(
        model=model,
        datamodule=datamodule,
    )

    # Verify checkpoint
    checkpoint = find_checkpoint(category)

    if checkpoint:
        print(f"Training completed: {category}")
        print(f"Checkpoint: {checkpoint}")
        return True

    print(f"WARNING: No checkpoint found for {category}")
    return False


if __name__ == "__main__":
    print("MVTec AD - PatchCore Training")
    print(f"Dataset: {DATASET_ROOT.resolve()}")

    successful = []
    failed = []

    for category in CATEGORIES:
        try:
            result = train_category(category)

            if result:
                successful.append(category)
            else:
                failed.append(category)

        except Exception as error:
            print(f"\nERROR training {category}: {error}")
            failed.append(category)

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)

    print(f"Successful or already trained: {len(successful)}/15")
    print("Successful:", successful)

    print(f"\nFailed: {len(failed)}")
    print("Failed:", failed)

    print("\nTraining process finished.")
