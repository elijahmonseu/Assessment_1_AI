
import pandas as pd
from scipy.stats import binomtest

df = pd.read_csv("data/final_test_predictions.csv")

a_correct = df["algorithm_a_prediction"] == df["class"]
b_correct = df["algorithm_b_prediction"] == df["class"]

both_correct = (a_correct & b_correct).sum()
both_wrong = (~a_correct & ~b_correct).sum()

a_correct_b_wrong = (a_correct & ~b_correct).sum()
a_wrong_b_correct = (~a_correct & b_correct).sum()

print("========== PAIRED CLASSIFICATION RESULTS ==========")
print("Both algorithms correct:", both_correct)
print("Both algorithms incorrect:", both_wrong)
print("Algorithm A correct, B incorrect:", a_correct_b_wrong)
print("Algorithm A incorrect, B correct:", a_wrong_b_correct)

discordant = a_correct_b_wrong + a_wrong_b_correct

if discordant == 0:
    p_value = 1.0
else:
    result = binomtest(
        a_correct_b_wrong,
        n=discordant,
        p=0.5,
        alternative="two-sided"
    )
    p_value = result.pvalue

print("\n========== MCNEMAR'S TEST ==========")
print("Discordant pairs:", discordant)
print("P-value:", round(p_value, 6))
print("Significance level: 0.05")

if p_value < 0.05:
    print("Result: Statistically significant difference.")
else:
    print("Result: No statistically significant difference.")

print("\nStatistical comparison completed.")
