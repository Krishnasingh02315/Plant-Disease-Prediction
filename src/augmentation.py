import tensorflow as tf
import matplotlib.pyplot as plt

try:
    from .dataset_paths import TRAIN_DIR, REPORT_DIR
except ImportError:
    from dataset_paths import TRAIN_DIR, REPORT_DIR

# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 9

# Load 9 training images
dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Data augmentation layers
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomContrast(0.1)
])

# Get one batch
images, labels = next(iter(dataset))

# Apply augmentation
augmented_images = data_augmentation(images, training=True)

# Display original and augmented images
plt.figure(figsize=(14, 8))

for i in range(9):

    # Original image
    plt.subplot(3, 6, 2 * i + 1)
    plt.imshow(images[i].numpy().astype("uint8"))
    plt.title("Original")
    plt.axis("off")

    # Augmented image
    plt.subplot(3, 6, 2 * i + 2)
    plt.imshow(
        tf.clip_by_value(augmented_images[i], 0, 255).numpy().astype("uint8")
    )
    plt.title("Augmented")
    plt.axis("off")

plt.tight_layout()

# Save visualization
REPORT_DIR.mkdir(parents=True, exist_ok=True)
plt.savefig(REPORT_DIR / "augmented_samples.png", dpi=150)

plt.show()

print("DATA AUGMENTATION COMPLETED!")
print(f"Saved: {REPORT_DIR / 'augmented_samples.png'}")