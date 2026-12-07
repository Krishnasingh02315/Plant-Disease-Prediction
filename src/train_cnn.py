import os
import sys
import tensorflow as tf
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT PATH CONFIGURATION
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from models.cnn_model import build_cnn_model

try:
    from .dataset_paths import DATASET_DIR
except ImportError:
    from dataset_paths import DATASET_DIR

# ==========================================
# 2. DATASET CONFIGURATION
# ==========================================

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VALID_DIR = os.path.join(DATASET_DIR, "valid")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5

# ==========================================
# 3. OUTPUT DIRECTORIES
# ==========================================

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================
# 4. LOAD TRAINING DATA
# ==========================================

print("\nLoading complete training dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

# ==========================================
# 5. LOAD VALIDATION DATA
# ==========================================

print("\nLoading complete validation dataset...")

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

# ==========================================
# 6. CHECK DATASET
# ==========================================

if train_dataset.class_names != valid_dataset.class_names:
    raise ValueError("Training and validation classes do not match!")

if len(train_dataset.class_names) != 38:
    raise ValueError(
        f"Expected 38 classes, found {len(train_dataset.class_names)}."
    )

class_names = train_dataset.class_names

print("\nTotal classes:", len(class_names))

# ==========================================
# 7. OPTIMIZE DATA PIPELINE
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
valid_dataset = valid_dataset.prefetch(AUTOTUNE)

# ==========================================
# 8. BUILD CNN MODEL
# ==========================================

print("\nBuilding CNN model...")

model = build_cnn_model()

model.summary()

# ==========================================
# 9. TRAINING CALLBACKS
# ==========================================

checkpoint_path = os.path.join(
    MODEL_DIR,
    "cnn_best_model.keras"
)

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        os.path.join(REPORT_DIR, "cnn_training_history.csv")
    )
]

# ==========================================
# 10. START FULL TRAINING
# ==========================================

print("\nStarting FULL CNN training...")
print("Maximum epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)

history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# 11. SAVE FINAL MODEL
# ==========================================

final_model_path = os.path.join(
    MODEL_DIR,
    "cnn_final_model.keras"
)

model.save(final_model_path)

print("\nFinal CNN model saved:", final_model_path)

# ==========================================
# 12. PLOT ACCURACY
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Training and Validation Accuracy")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(REPORT_DIR, "cnn_accuracy.png"),
    dpi=150
)

plt.close()

# ==========================================
# 13. PLOT LOSS
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(REPORT_DIR, "cnn_loss.png"),
    dpi=150
)

plt.close()

# ==========================================
# 14. DISPLAY RESULTS
# ==========================================

print("\n========== CNN TRAINING RESULTS ==========")

print(
    "Best Validation Accuracy:",
    round(max(history.history["val_accuracy"]) * 100, 2),
    "%"
)

print(
    "Best Training Accuracy:",
    round(max(history.history["accuracy"]) * 100, 2),
    "%"
)

print("\nCNN TRAINING COMPLETED!")