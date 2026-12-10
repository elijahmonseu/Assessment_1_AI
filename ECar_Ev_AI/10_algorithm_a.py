
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

df = pd.read_csv("data/development_data.csv")

def classify_car(row):

    if row["safety"] == "low" or row["persons"] == 2:
        return "unacc"

    if (
        row["safety"] in ["med", "high"]
        and row["buying"] in ["high", "vhigh"]
        and row["maint"] in ["high", "vhigh"]
    ):
        return "unacc"

    if (
        row["safety"] == "high"
        and row["buying"] in ["low", "med"]
        and row["lug_boot"] in ["med", "big"]
    ):
        return "vgood"

    if (
        row["safety"] in ["med", "high"]
        and row["buying"] in ["low", "med"]
        and row["maint"] in ["low", "med"]
    ):
        return "good"

    return "acc"

df["prediction"] = df.apply(classify_car, axis=1)

y_true = df["class"]
y_pred = df["prediction"]

class_order = ["unacc", "acc", "good", "vgood"]

print("ALGORITHM A - REVISED DEVELOPMENT EVALUATION")

print("\nAccuracy:")
print(round(accuracy_score(y_true, y_pred), 4))

print("\nMacro F1-score:")
print(round(f1_score(
    y_true,
    y_pred,
    labels=class_order,
    average="macro",
    zero_division=0
), 4))

print("\nClassification report:")
print(classification_report(
    y_true,
    y_pred,
    labels=class_order,
    zero_division=0
))

print("\nConfusion matrix:")
print(pd.DataFrame(
    confusion_matrix(y_true, y_pred, labels=class_order),
    index=class_order,
    columns=class_order
))

print("\nPREDICTION DISTRIBUTION")
print(df["prediction"].value_counts().reindex(
    class_order, fill_value=0
))

df.to_csv("data/algorithm_a_revised_predictions.csv", index=False)

print("\nRevised Algorithm A evaluation completed.")
