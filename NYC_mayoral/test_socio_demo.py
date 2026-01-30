import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === Load flat sociodemo score file ===
df = pd.read_csv("sociodemo_scores_flat_nyc.csv")  # adjust path if needed

# === A. SCORE RANKING BY DEMOGRAPHIC LEVEL ===
print("\n🔍 Average sociodemo score by demographic and level (pivoted):\n")

for var in df["demographic"].unique():
    subset = df[df["demographic"] == var]
    pivot = subset.groupby(["level", "candidate"])["score"].mean().unstack().round(1)
    print(f"\n📊 {var}")
    print(pivot)

# === Optional: Plot a few as heatmaps ===
plot_vars = ["perc_white", "perc_latino", "perc_black", "median_income"]
for var in plot_vars:
    subset = df[df["demographic"] == var]
    pivot = subset.groupby(["level", "candidate"])["score"].mean().unstack().round(1)
    plt.figure(figsize=(7, 2.5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="coolwarm")
    plt.title(f"Avg Score by {var} Level")
    plt.tight_layout()
    plt.show()

# === B. PER-PRECINCT WINNER MAP ===
print("\n🗺️ Computing per-precinct sociodemo score winner...")

# Aggregate to precinct-level average scores
precinct_scores = df.groupby(["precinct", "candidate"])["sociodemo_score"].mean().reset_index()

# Get winning candidate per precinct
winners = precinct_scores.loc[precinct_scores.groupby("precinct")["sociodemo_score"].idxmax()]
winners = winners[["precinct", "candidate"]]

# Count wins
print("\n🏆 Winner share by precinct:")
print(winners["candidate"].value_counts(normalize=True).round(3))

# Optional: Export winner table
winners.to_csv("precinct_sociodemo_winners.csv", index=False)
print("\n✅ Saved: precinct_sociodemo_winners.csv")
