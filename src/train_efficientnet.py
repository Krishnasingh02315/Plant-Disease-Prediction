import json
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from efficientnet_model import build_efficientnet_model

try:
    from .dataset_paths import DATASET_DIR
except ImportError:
    from dataset_paths import DATASET_DIR

# =====================================
# 1. PROJECT CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = DATASET_DIR / "train"
VALID_DIR = DATASET_DIR / "valid"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
NUM_CLASSES = 38

# =====================================
# 2. CHECK DATASET
# =====================================

if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")

if not VALID_DIR.exists():
    raise FileNotFoundError(f"Validation folder not found: {VALID_DIR}")

print("\nDataset paths verified!")

# =====================================
# 3. LOAD TRAINING DATA
# =====================================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

# =====================================
# 4. LOAD VALIDATION DATA
# =====================================

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

# =====================================
# 5. VERIFY CLASS NAMES
# =====================================

class_names = train_dataset.class_names

if len(class_names) != NUM_CLASSES:
    raise ValueError("Expected exactly 38 classes.")

if class_names != valid_dataset.class_names:
    raise ValueError("Training and validation classes do not match.")

with open(REPORT_DIR / "class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

print("\nAll 38 classes verified!")

# =====================================
# 6. OPTIMIZE DATA PIPELINE
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
valid_dataset = valid_dataset.prefetch(AUTOTUNE)

# =====================================
# 7. BUILD MODEL
# =====================================

print("\nBuilding EfficientNetB0...")

model = build_efficientnet_model()

model.summary()

# =====================================
# 8. CALLBACKS
# =====================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "efficientnet_best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=1,
        min_lr=0.00001,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        str(REPORT_DIR / "efficientnet_training_history.csv")
    )
]

# =====================================
# 9. TRAIN MODEL
# =====================================

print("\n===================================")
print("EFFICIENTNETB0 TRAINING STARTED")
print("===================================")

history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# =====================================
# 10. SAVE FINAL MODEL
# =====================================

model.save(
    str(MODEL_DIR / "efficientnet_final_model.keras")
)

# =====================================
# 11. SAVE ACCURACY GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("EfficientNetB0 Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(REPORT_DIR / "efficientnet_accuracy.png")
plt.close()

# =====================================
# 12. SAVE LOSS GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("EfficientNetB0 Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(REPORT_DIR / "efficientnet_loss.png")
plt.close()

print("\nEFFICIENTNETB0 TRAINING COMPLETED!")

print(
    f"Best validation accuracy: "
    f"{max(history.history['val_accuracy']) * 100:.2f}%"
)