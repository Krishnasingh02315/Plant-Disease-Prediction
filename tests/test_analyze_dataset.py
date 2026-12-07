import tempfile
import unittest
from pathlib import Path

from src.analyze_dataset import analyze_split


class AnalyzeDatasetTests(unittest.TestCase):
    def test_writes_counts_and_chart_for_supported_images(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            apple_dir = root / "train" / "Apple___healthy"
            tomato_dir = root / "train" / "Tomato___Early_blight"
            apple_dir.mkdir(parents=True)
            tomato_dir.mkdir(parents=True)
            (apple_dir / "leaf.JPG").write_bytes(b"image")
            (apple_dir / "leaf.png").write_bytes(b"image")
            (apple_dir / "notes.txt").write_text("not an image", encoding="utf-8")
            (apple_dir / "subdirectory.png").mkdir()
            (tomato_dir / "leaf.jpeg").write_bytes(b"image")

            report = analyze_split(root, "train", root / "reports")

            self.assertEqual(
                report.to_dict("records"),
                [
                    {"Class": "Apple___healthy", "Image_Count": 2},
                    {"Class": "Tomato___Early_blight", "Image_Count": 1},
                ],
            )
            self.assertTrue((root / "reports" / "train_class_distribution.csv").is_file())
            self.assertTrue((root / "reports" / "train_class_distribution.png").is_file())

    def test_missing_split_fails_with_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(FileNotFoundError, "valid"):
                analyze_split(root, "valid", root / "reports")

    def test_empty_split_fails_instead_of_writing_empty_report(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "train" / "Apple___healthy").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "No supported images"):
                analyze_split(root, "train", root / "reports")


if __name__ == "__main__":
    unittest.main()
