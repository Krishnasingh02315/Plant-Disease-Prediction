import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

try:
    from .dataset_paths import DATASET_DIR, PROJECT_ROOT
except ImportError:
    from dataset_paths import DATASET_DIR, PROJECT_ROOT

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_SPLITS = ("train", "valid")


def analyze_split(dataset_dir: Path, split: str, output_dir: Path) -> pd.DataFrame:
    split_dir = dataset_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")

    classes = sorted(path for path in split_dir.iterdir() if path.is_dir())
    if not classes:
        raise ValueError(f"No class directories found in dataset split: {split_dir}")

    counts = [
        {
            "Class": class_dir.name,
            "Image_Count": sum(
                path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                for path in class_dir.iterdir()
            ),
        }
        for class_dir in classes
    ]
    if not any(row["Image_Count"] for row in counts):
        raise ValueError(f"No supported images found in dataset split: {split_dir}")

    report = pd.DataFrame(counts)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{split}_class_distribution.csv"
    chart_path = output_dir / f"{split}_class_distribution.png"
    report.to_csv(csv_path, index=False)

    figure_height = max(6, min(18, len(report) * 0.28))
    figure, axis = plt.subplots(figsize=(16, figure_height))
    axis.barh(report["Class"], report["Image_Count"])
    axis.set_xlabel("Number of Images")
    axis.set_ylabel("Plant Disease Classes")
    axis.set_title(f"{split.title()} Dataset Class Distribution")
    axis.invert_yaxis()
    figure.tight_layout()
    figure.savefig(chart_path, dpi=150)
    plt.close(figure)

    print(f"\n{split.title()} class distribution:")
    print(report.to_string(index=False))
    print(f"Total classes: {len(report)}")
    print(f"Total images: {int(report['Image_Count'].sum())}")
    print(f"CSV saved: {csv_path}")
    print(f"Chart saved: {chart_path}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Count supported image files per plant-disease class."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help="Directory containing train/ and valid/ (or set PLANT_DATASET_DIR).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Directory for CSV reports and charts.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=DEFAULT_SPLITS,
        default=DEFAULT_SPLITS,
        help="Dataset splits to analyze.",
    )
    args = parser.parse_args(argv)

    dataset_dir = args.dataset_dir.expanduser()
    output_dir = args.output_dir.expanduser()
    for split in args.splits:
        analyze_split(dataset_dir, split, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
