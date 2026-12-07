import tensorflow as tf

try:
    from .dataset_paths import TRAIN_DIR, VALID_DIR
except ImportError:
    from dataset_paths import TRAIN_DIR, VALID_DIR

# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Load training dataset
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True
)

# Load validation dataset
valid_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = train_dataset.class_names
if class_names != valid_dataset.class_names:
    raise ValueError("Training and validation class names do not match!")

# Normalize pixel values
normalization_layer = tf.keras.layers.Rescaling(1./255)

train_dataset = train_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

valid_dataset = valid_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

# Improve loading performance
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

valid_dataset = valid_dataset.prefetch(
    buffer_size=AUTOTUNE
)

# Display information
print("\nDATA PREPROCESSING COMPLETED")

print("Number of classes:", len(class_names))

for images, labels in train_dataset.take(1):
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Minimum pixel value:", float(tf.reduce_min(images)))
    print("Maximum pixel value:", float(tf.reduce_max(images)))