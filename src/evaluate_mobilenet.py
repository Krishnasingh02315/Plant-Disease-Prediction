import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)

try:
    from .dataset_paths import VALID_DIR
except ImportError:
    from dataset_paths import VALID_DIR

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    PROJECT_ROOT, "models", "mobilenet_final_model.keras"
)

REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
CLASS_NAMES_PATH = os.path.join(REPORTS_DIR, "class_names.json")

os.makedirs(REPORTS_DIR, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading MobileNetV2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

print("\nLoading validation dataset...")

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    VALID_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = valid_dataset.class_names

# Check class names against the saved training class list
with open(CLASS_NAMES_PATH, "r") as file:
    saved_class_names = json.load(file)

if class_names != saved_class_names:
    raise ValueError("Class names do not match the training class order!")

print(f"\nTotal classes: {len(class_names)}")
print("Generating predictions...")

# Get actual labels
y_true = np.concatenate([
    labels.numpy() for _, labels in valid_dataset
])

# Generate predictions
predictions = model.predict(valid_dataset, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Calculate accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\n========== MOBILENETV2 EVALUATION ==========")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")

# Classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

# Save classification report
report_path = os.path.join(
    REPORTS_DIR, "mobilenet_classification_report.txt"
)

with open(report_path, "w") as file:
    file.write("MOBILENETV2 EVALUATION\n")
    file.write(f"Validation Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(report)

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(len(class_names))
)

fig, ax = plt.subplots(figsize=(22, 22))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    colorbar=False
)

plt.title("MobileNetV2 Confusion Matrix")
plt.tight_layout()

cm_path = os.path.join(
    REPORTS_DIR, "mobilenet_confusion_matrix.png"
)

plt.savefig(cm_path, dpi=300)
plt.close()

print("\nEvaluation completed successfully!")
print(f"Classification report: {report_path}")
print(f"Confusion matrix: {cm_path}")