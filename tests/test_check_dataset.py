import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.check_dataset import check_split


class CheckDatasetTests(unittest.TestCase):
    def test_counts_only_supported_images_and_reports_corrupt_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            class_dir = root / "train" / "Tomato___healthy"
            class_dir.mkdir(parents=True)
            Image.new("RGB", (4, 4), "green").save(class_dir / "leaf.PNG")
            (class_dir / "broken.jpg").write_bytes(b"not an image")
            (class_dir / "notes.txt").write_text("ignored", encoding="utf-8")

            result = check_split(root, "train")

            self.assertEqual(
                result,
                {"total_images": 2, "valid_images": 1, "corrupted_images": 1},
            )

    def test_missing_split_fails_with_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(FileNotFoundError, "valid"):
                check_split(Path(temporary_directory), "valid")


if __name__ == "__main__":
    unittest.main()
