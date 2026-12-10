
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("data/test_data.csv")

class_order = ["unacc", "acc", "good", "vgood"]

def classify_algorithm_a(row):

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

scores = {
    "safety": {"low": 0, "med": 15, "high": 30},
    "persons": {2: 0, 4: 12, 5: 20},
    "buying": {"vhigh": 0, "high": 5, "med": 10, "low": 15},
    "maint": {"vhigh": 0, "high": 5, "med": 10, "low": 15},
    "lug_boot": {"small": 0, "med": 8, "big": 15},
    "doors": {2: 0, 3: 2, 4: 3, 5: 5}
}

df["weighted_score"] = sum(
    df[attribute].map(value_scores)
    for attribute, value_scores in scores.items()
)

def classify_algorithm_b(row):

    if row["safety"] == "low" or row["persons"] == 2:
        return "unacc"

    if row["buying"] == "vhigh" and row["maint"] == "vhigh":
        return "unacc"

    score = row["weighted_score"]

    if score <= 60:
        return "unacc"
    elif score <= 72:
        return "acc"
    elif score <= 80:
        return "good"
    return "vgood"

df["algorithm_a_prediction"] = df.apply(
    classify_algorithm_a, axis=1
)

df["algorithm_b_prediction"] = df.apply(
    classify_algorithm_b, axis=1
)

y_true = df["class"]

results = {}

for name, predictions in [
    ("ALGORITHM A", df["algorithm_a_prediction"]),
    ("ALGORITHM B", df["algorithm_b_prediction"])
]:

    accuracy = accuracy_score(y_true, predictions)
    macro_f1 = f1_score(
        y_true,
        predictions,
        labels=class_order,
        average="macro",
        zero_division=0
    )

    results[name] = {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }

    print("\n==========", name, "==========")

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification report:")
    print(classification_report(
        y_true,
        predictions,
        labels=class_order,
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(
        y_true,
        predictions,
        labels=class_order
    ))

    print("\nPrediction distribution:")
    print(
        predictions.value_counts()
        .reindex(class_order, fill_value=0)
    )

print("\n========== FINAL TEST COMPARISON ==========")

for metric in ["accuracy", "macro_f1"]:
    print(
        metric,
        "| Algorithm A:",
        round(results["ALGORITHM A"][metric], 4),
        "| Algorithm B:",
        round(results["ALGORITHM B"][metric], 4)
    )

df.to_csv(
    "data/final_test_predictions.csv",
    index=False
)

print("\nFinal test predictions saved successfully.")