
import pandas as pd

SCORES = {
    "safety": {"low": 0, "med": 15, "high": 30},
    "persons": {2: 0, 4: 12, 5: 20},
    "buying": {"vhigh": 0, "high": 5, "med": 10, "low": 15},
    "maint": {"vhigh": 0, "high": 5, "med": 10, "low": 15},
    "lug_boot": {"small": 0, "med": 8, "big": 15},
    "doors": {2: 0, 3: 2, 4: 3, 5: 5}
}

def calculate_weighted_score(row):
    return sum(
        SCORES[attribute][row[attribute]]
        for attribute in SCORES
    )

def classify_algorithm_b(row):

    if row["safety"] == "low" or row["persons"] == 2:
        return "unacc"

    if row["buying"] == "vhigh" and row["maint"] == "vhigh":
        return "unacc"

    score = calculate_weighted_score(row)

    if score <= 60:
        return "unacc"
    elif score <= 72:
        return "acc"
    elif score <= 80:
        return "good"
    else:
        return "vgood"

if __name__ == "__main__":

    df = pd.read_csv("data/development_data.csv")

    df["weighted_score"] = df.apply(
        calculate_weighted_score,
        axis=1
    )

    df["prediction"] = df.apply(
        classify_algorithm_b,
        axis=1
    )

    print("Algorithm B completed.")
    print("\nPrediction distribution:")
    print(df["prediction"].value_counts())

    df.to_csv(
        "data/algorithm_b_development_predictions.csv",
        index=False
    )

    print("\nPredictions saved successfully.")