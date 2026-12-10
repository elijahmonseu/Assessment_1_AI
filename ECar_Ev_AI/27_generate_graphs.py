
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_recall_fscore_support
)

df = pd.read_csv("data/final_test_predictions.csv")

output_folder = Path("graphs")
output_folder.mkdir(exist_ok=True)

class_order = ["unacc", "acc", "good", "vgood"]

y_true = df["class"]
pred_a = df["algorithm_a_prediction"]
pred_b = df["algorithm_b_prediction"]

accuracy_a = accuracy_score(y_true, pred_a)
accuracy_b = accuracy_score(y_true, pred_b)

f1_a = f1_score(
    y_true, pred_a,
    labels=class_order,
    average="macro",
    zero_division=0
)

f1_b = f1_score(
    y_true, pred_b,
    labels=class_order,
    average="macro",
    zero_division=0
)

cm_a = confusion_matrix(
    y_true, pred_a,
    labels=class_order
)

plt.figure(figsize=(7, 5))
plt.imshow(cm_a)
plt.title("Algorithm A - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(range(4), class_order)
plt.yticks(range(4), class_order)

for i in range(4):
    for j in range(4):
        plt.text(j, i, cm_a[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.savefig(output_folder / "algorithm_a_confusion_matrix.png", dpi=300)
plt.close()

cm_b = confusion_matrix(
    y_true, pred_b,
    labels=class_order
)

plt.figure(figsize=(7, 5))
plt.imshow(cm_b)
plt.title("Algorithm B - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(range(4), class_order)
plt.yticks(range(4), class_order)

for i in range(4):
    for j in range(4):
        plt.text(j, i, cm_b[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.savefig(output_folder / "algorithm_b_confusion_matrix.png", dpi=300)
plt.close()

metrics = ["Accuracy", "Macro F1-score"]
values_a = [accuracy_a, f1_a]
values_b = [accuracy_b, f1_b]

x = range(len(metrics))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar([i - width / 2 for i in x], values_a, width, label="Algorithm A")
plt.bar([i + width / 2 for i in x], values_b, width, label="Algorithm B")

plt.title("Overall Performance Comparison")
plt.ylabel("Score")
plt.xticks(list(x), metrics)
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig(output_folder / "overall_performance_comparison.png", dpi=300)
plt.close()

actual_counts = y_true.value_counts().reindex(class_order, fill_value=0)
a_counts = pred_a.value_counts().reindex(class_order, fill_value=0)
b_counts = pred_b.value_counts().reindex(class_order, fill_value=0)

x = range(len(class_order))
width = 0.25

plt.figure(figsize=(9, 5))
plt.bar([i - width for i in x], actual_counts, width, label="Actual")
plt.bar(x, a_counts, width, label="Algorithm A")
plt.bar([i + width for i in x], b_counts, width, label="Algorithm B")

plt.title("Actual vs Predicted Class Distribution")
plt.xlabel("Car Evaluation Class")
plt.ylabel("Number of Records")
plt.xticks(list(x), class_order)
plt.legend()
plt.tight_layout()
plt.savefig(output_folder / "class_distribution_comparison.png", dpi=300)
plt.close()

_, _, class_f1_a, _ = precision_recall_fscore_support(
    y_true, pred_a,
    labels=class_order,
    zero_division=0
)

_, _, class_f1_b, _ = precision_recall_fscore_support(
    y_true, pred_b,
    labels=class_order,
    zero_division=0
)

x = range(len(class_order))

plt.figure(figsize=(9, 5))
plt.bar([i - width / 2 for i in x], class_f1_a, width, label="Algorithm A")
plt.bar([i + width / 2 for i in x], class_f1_b, width, label="Algorithm B")

plt.title("Per-Class F1-score Comparison")
plt.xlabel("Car Evaluation Class")
plt.ylabel("F1-score")
plt.xticks(list(x), class_order)
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig(output_folder / "per_class_f1_comparison.png", dpi=300)
plt.close()

print("All five graphs generated successfully!")
print("Saved inside the graphs folder.")