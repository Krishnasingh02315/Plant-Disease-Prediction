import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Create reports folder if it does not exist
Path("reports").mkdir(exist_ok=True)

# Model evaluation results
data = {
    "Model": [
        "CNN",
        "MobileNetV2",
        "EfficientNetB0"
    ],
    "Accuracy (%)": [
        88.85,
        95.56,
        97.64
    ],
    "Precision (%)": [
        89.78,
        95.71,
        97.68
    ],
    "Recall (%)": [
        88.75,
        95.53,
        97.62
    ],
    "F1-Score (%)": [
        88.88,
        95.51,
        97.61
    ]
}

df = pd.DataFrame(data)

# Display comparison
print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 65)
print(df.to_string(index=False))

# Save comparison table
df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# Create accuracy graph
plt.figure(figsize=(10, 6))

plt.bar(
    df["Model"],
    df["Accuracy (%)"]
)

plt.title("Plant Disease Prediction Model Accuracy")
plt.xlabel("Models")
plt.ylabel("Validation Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(df["Accuracy (%)"]):
    plt.text(i, value + 0.5, f"{value:.2f}%", ha="center")

plt.tight_layout()

plt.savefig(
    "reports/model_accuracy_comparison.png",
    dpi=300
)

plt.show()

print("\nComparison completed successfully!")
print("Files saved in the reports folder.")