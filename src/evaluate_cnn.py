import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

try:
    from .dataset_paths import VALID_DIR
except ImportError:
    from dataset_paths import VALID_DIR

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "cnn_continued_best_model.keras"
)


REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")

# ==========================================
# 2. CONFIGURATION
# ==========================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# ==========================================
# 3. LOAD MODEL
# ==========================================

print("\nLoading trained CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("CNN model loaded successfully!")

# ==========================================
# 4. LOAD VALIDATION DATASET
# ==========================================

print("\nLoading validation dataset...")

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = valid_dataset.class_names

# ==========================================
# 5. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_true = np.concatenate([
    labels.numpy()
    for _, labels in valid_dataset
])

y_true = np.argmax(y_true, axis=1)

y_prob = model.predict(valid_dataset)

y_pred = np.argmax(y_prob, axis=1)

# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print(report)

report_path = os.path.join(
    REPORT_DIR,
    "cnn_classification_report.txt"
)

with open(report_path, "w") as file:
    file.write(report)

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(22, 18))

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)

plt.tight_layout()

cm_path = os.path.join(
    REPORT_DIR,
    "cnn_confusion_matrix.png"
)

plt.savefig(cm_path, dpi=200)
plt.close()

# ==========================================
# 8. FINAL ACCURACY
# ==========================================

accuracy = np.mean(y_true == y_pred) * 100

print("\n========== CNN EVALUATION RESULTS ==========")

print("Validation Accuracy:", round(accuracy, 2), "%")

print("\nClassification report saved:", report_path)
print("Confusion matrix saved:", cm_path)

print("\nCNN EVALUATION COMPLETED!")