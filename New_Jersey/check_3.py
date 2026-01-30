import pandas as pd

df = pd.read_csv("output/precinct_candidate_scores_from_alignment_softmax.csv")

# Summary by candidate using softmax
summary = (
    df.groupby("candidate")["softmax_score"]
      .agg(["count", "mean", "std", "min", "max"])
      .sort_values("mean", ascending=False)
)

print("\n🔍 Softmax Score Summary per Candidate:\n")
print(summary.round(4))

# How many blocks does each candidate "win"?
winners = df.loc[df.groupby("precinct")["softmax_score"].idxmax()]
print("\nBlock wins per candidate:")
print(winners["candidate"].value_counts())
