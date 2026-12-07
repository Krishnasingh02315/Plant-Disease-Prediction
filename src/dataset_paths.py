import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_DATASET_DIR = Path(
    r"D:\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)"
)
DEFAULT_DATASET_DIR = (
    LEGACY_DATASET_DIR if LEGACY_DATASET_DIR.is_dir() else PROJECT_ROOT / "dataset"
)
DATASET_DIR = Path(
    os.getenv("PLANT_DATASET_DIR", str(DEFAULT_DATASET_DIR))
).expanduser()
TRAIN_DIR = DATASET_DIR / "train"
VALID_DIR = DATASET_DIR / "valid"
REPORT_DIR = PROJECT_ROOT / "reports"
