import os
import random
import matplotlib.pyplot as plt
from PIL import Image

try:
    from .dataset_paths import TRAIN_DIR, REPORT_DIR
except ImportError:
    from dataset_paths import TRAIN_DIR, REPORT_DIR

# Get all 38 plant disease classes
classes = sorted(os.listdir(TRAIN_DIR))

# Select 9 random classes
selected_classes = random.sample(classes, 9)

# Display images
plt.figure(figsize=(15, 12))

for index, class_name in enumerate(selected_classes):

    class_path = os.path.join(TRAIN_DIR, class_name)

    image_files = [
        f for f in os.listdir(class_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    image_name = random.choice(image_files)
    image_path = os.path.join(class_path, image_name)

    image = Image.open(image_path).convert("RGB")

    plt.subplot(3, 3, index + 1)
    plt.imshow(image)
    plt.title(class_name, fontsize=9)
    plt.axis("off")

plt.tight_layout()

# Save visualization
REPORT_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(REPORT_DIR / "sample_plant_images.png", dpi=150)

plt.show()

print("9 sample images displayed successfully!")
print(f"Saved: {REPORT_DIR / 'sample_plant_images.png'}")