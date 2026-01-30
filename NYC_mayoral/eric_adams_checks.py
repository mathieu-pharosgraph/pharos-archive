import pandas as pd

# === Load composite score data ===
INPUT_PATH = "output/precinct_candidate_scores_composite_nyc.csv"
df = pd.read_csv(INPUT_PATH)

# === Filter for Eric Adams only
df_adams = df[df["candidate"].str.lower().str.strip() == "eric adams"]

# === Score components to inspect
score_columns = [
    "softmax_score",
    "sociodemo_scaled",
    "poll_prior",
    "visibility_score",
    "moral_salience_weighted_norm",
    "composite_score"
]

# === Compute and print descriptive stats
print(f"\n🔎 Score distribution for Eric Adams across {len(df_adams)} precincts:\n")
summary = df_adams[score_columns].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
print(summary.T)

# === Optional: print unique values per score (to detect compression)
for col in score_columns:
    unique_vals = df_adams[col].nunique()
    print(f"🧮 {col} — unique values: {unique_vals}")
    if unique_vals < 10:
        print(df_adams[col].value_counts().sort_index())
        print()
