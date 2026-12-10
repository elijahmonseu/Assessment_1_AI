
import pandas as pd

df = pd.read_csv("data/development_data.csv")

candidates = {
    "Vgood - High safety, low/medium buying and maintenance, big boot": (
        (df["safety"] == "high")
        & df["buying"].isin(["low", "med"])
        & df["maint"].isin(["low", "med"])
        & (df["lug_boot"] == "big")
        & (df["persons"] != 2)
    ),

    "Good - High safety, low buying, low/medium maintenance, small boot": (
        (df["safety"] == "high")
        & (df["buying"] == "low")
        & df["maint"].isin(["low", "med"])
        & (df["lug_boot"] == "small")
        & (df["persons"] != 2)
    ),

    "Good - Medium safety, low buying, low/medium maintenance, big boot": (
        (df["safety"] == "med")
        & (df["buying"] == "low")
        & df["maint"].isin(["low", "med"])
        & (df["lug_boot"] == "big")
        & (df["persons"] != 2)
    ),

    "Good - Combined narrower conditions": (
        (
            (df["safety"] == "high")
            & (df["buying"] == "low")
            & df["maint"].isin(["low", "med"])
            & (df["lug_boot"] == "small")
        )
        |
        (
            (df["safety"] == "med")
            & (df["buying"] == "low")
            & df["maint"].isin(["low", "med"])
            & (df["lug_boot"] == "big")
        )
    ) & (df["persons"] != 2)
}

class_order = ["unacc", "acc", "good", "vgood"]

for name, condition in candidates.items():

    subset = df[condition]

    counts = subset["class"].value_counts().reindex(
        class_order, fill_value=0
    )

    print(f"\n{name}")
    print("Records covered:", len(subset))

    if len(subset) == 0:
        continue

    print("\nActual class counts:")
    print(counts)

    print("\nActual class percentages:")
    print((counts / len(subset) * 100).round(2))

print("\nFinal candidate analysis completed.")