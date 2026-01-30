import pandas as pd

df = pd.read_csv("outputs/nj_candidate_issue_block_scores.csv")

summary = df.groupby("candidate")["score"].sum().sort_values(ascending=False)
print(summary)
