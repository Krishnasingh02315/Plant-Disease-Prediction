import os
import tensorflow as tf

try:
    from .dataset_paths import DATASET_DIR
except ImportError:
    from dataset_paths import DATASET_DIR

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "cnn_best_model.keras"
)

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VALID_DIR = os.path.join(DATASET_DIR, "valid")

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")

# ==========================================
# 2. CONFIGURATION
# ==========================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

INITIAL_EPOCH = 5
TOTAL_EPOCHS = 10

# ==========================================
# 3. LOAD DATASET
# ==========================================

print("\nLoading training dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

print("\nLoading validation dataset...")

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

if train_dataset.class_names != valid_dataset.class_names:
    raise ValueError("Dataset classes do not match!")

if len(train_dataset.class_names) != 38:
    raise ValueError(
        f"Expected 38 classes, found {len(train_dataset.class_names)}."
    )

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
valid_dataset = valid_dataset.prefetch(AUTOTUNE)

# ==========================================
# 4. LOAD EXISTING CNN MODEL
# ==========================================

print("\nLoading previously trained CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

if model.output_shape[-1] != len(train_dataset.class_names):
    raise ValueError(
        "Loaded CNN output count does not match the dataset class count."
    )

print("Existing CNN model loaded successfully!")

# ==========================================
# 5. CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(
            MODEL_DIR,
            "cnn_continued_best_model.keras"
        ),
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
        os.path.join(
            REPORT_DIR,
            "cnn_continued_history.csv"
        )
    )
]

# ==========================================
# 6. CONTINUE TRAINING
# ==========================================

print("\nContinuing CNN training from epoch 5...")

history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    initial_epoch=INITIAL_EPOCH,
    epochs=TOTAL_EPOCHS,
    callbacks=callbacks
)

# ==========================================
# 7. SAVE FINAL MODEL
# ==========================================

final_path = os.path.join(
    MODEL_DIR,
    "cnn_continued_final_model.keras"
)

model.save(final_path)

print("\nContinued model saved:", final_path)

# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n========== CONTINUED CNN RESULTS ==========")

print(
    "Best validation accuracy in this run:",
    round(max(history.history["val_accuracy"]) * 100, 2),
    "%"
)

print("\nCNN CONTINUED TRAINING COMPLETED!")