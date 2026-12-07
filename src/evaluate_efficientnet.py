import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from .dataset_paths import VALID_DIR
except ImportError:
    from dataset_paths import VALID_DIR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "efficientnet_best_model.keras"
DATASET_PATH = VALID_DIR

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading EfficientNetB0 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

print("\nLoading validation dataset...")

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = valid_dataset.class_names

# Verify class names
with (REPORT_DIR / "class_names.json").open("r", encoding="utf-8") as file:
    saved_class_names = json.load(file)

if class_names != saved_class_names:
    raise ValueError("Class names do not match the saved training class order.")

valid_dataset = valid_dataset.prefetch(
    tf.data.AUTOTUNE
)

print("\nGenerating predictions...")

predictions = model.predict(valid_dataset)

y_pred = np.argmax(predictions, axis=1)

y_true = np.concatenate([
    labels.numpy()
    for _, labels in valid_dataset
])

# Accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\n" + "=" * 50)
print("EFFICIENTNETB0 EVALUATION RESULTS")
print("=" * 50)

print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")

# Classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)

print("\nClassification Report:\n")
print(report)

with open(
    REPORT_DIR / "efficientnet_classification_report.txt",
    "w"
) as file:
    file.write(report)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(22, 18))

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("EfficientNetB0 Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "efficientnet_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nEvaluation completed successfully!")
print("Reports saved inside the reports folder.")