from pathlib import Path

from PIL import Image, UnidentifiedImageError

try:
    from .dataset_paths import DATASET_DIR
except ImportError:
    from dataset_paths import DATASET_DIR


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def check_split(dataset_dir: Path, split: str) -> dict[str, int]:
    split_dir = dataset_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")

    image_paths = sorted(
        image_path
        for class_dir in split_dir.iterdir()
        if class_dir.is_dir()
        for image_path in class_dir.iterdir()
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No supported images found in dataset split: {split_dir}")

    valid_images = 0
    corrupted_images = 0
    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                image.verify()
            valid_images += 1
        except (UnidentifiedImageError, OSError) as error:
            corrupted_images += 1
            print(f"Corrupted: {image_path} ({error})")

    result = {
        "total_images": len(image_paths),
        "valid_images": valid_images,
        "corrupted_images": corrupted_images,
    }
    print(f"\n{split.title()} dataset:")
    print(f"Total images: {result['total_images']}")
    print(f"Valid images: {result['valid_images']}")
    print(f"Corrupted images: {result['corrupted_images']}")
    return result


def main() -> None:
    for split in ("train", "valid"):
        check_split(DATASET_DIR, split)

    print("\nDataset checking completed!")


if __name__ == "__main__":
    main()
