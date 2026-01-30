import pandas as pd
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ---------------------------
# Load Data
# ---------------------------

# Structured insights from LLM (includes salience, persuasion, etc.)
structured_file = Path("data/enriched_structured_insights_nj.jsonl")
rows = []
with structured_file.open() as f:
    for line in f:
        try:
            obj = json.loads(line.strip())
            s = json.loads(obj["structured"]) if "structured" in obj else {}
            s.update({
                "candidate": obj.get("candidate"),
                "issue": obj.get("issue"),
                "prompt_type": obj.get("prompt_type"),
            })
            rows.append(s)
        except Exception:
            continue

df = pd.DataFrame(rows)
df = df[df["prompt_type"] == "voter_pov"]

# Precinct metadata
turnout_df = pd.read_stata("data/socio_demo_politics_precinct_final_nj.dta")
turnout_df["county_name"] = turnout_df["county_name"].str.strip().str.lower()
turnout_df["precinct_code"] = turnout_df["precinct_num"].astype(str).str.zfill(3)

# ---------------------------
# Normalize / fill input fields
# ---------------------------

def safe_scale(col):
    return (col - col.min()) / (col.max() - col.min() + 1e-6)

df["salience_score"] = pd.to_numeric(df["salience_score"], errors="coerce").fillna(0)
df["persuasiveness_score"] = pd.to_numeric(df["persuasiveness_score"], errors="coerce").fillna(0)
df["emotion_score"] = pd.to_numeric(df.get("emotion_score", 0), errors="coerce").fillna(0)
df["moral_score"] = df.get("moral_charge", 0)

# Normalize inputs
df["salience_norm"] = safe_scale(df["salience_score"])
df["persuasion_norm"] = safe_scale(df["persuasiveness_score"])
df["emotion_norm"] = safe_scale(df["emotion_score"])
df["moral_norm"] = safe_scale(df.get("moral_score", 0))

# ---------------------------
# Alignment Boost by precinct partisanship
# ---------------------------

def get_alignment_boost(row, issue_moral=None):
    # You can refine this to look up issue-based alignment later
    if pd.isna(row.get("perc_vote_dem")):
        return 0
    elif row["perc_vote_dem"] > 0.55:
        return 1  # progressive alignment
    elif row["perc_vote_dem"] < 0.45:
        return 0.5  # weaker alignment
    return 0.75

# ---------------------------
# Turnout Opportunity Computation
# ---------------------------

results = []
for _, precinct in tqdm(turnout_df.iterrows(), total=len(turnout_df)):
    for _, row in df.iterrows():
        out = {
            "county_name": precinct["county_name"],
            "precinct_code": precinct["precinct_code"],
            "candidate": row["candidate"],
            "issue": row["issue"],
        }
        turnout_rate = precinct.get("totalvoterturnout1", 0) / 100
        alignment = get_alignment_boost(precinct)

        out["turnout_rate"] = turnout_rate
        out["turnout_headroom"] = 1 - turnout_rate

        score = (
            row["salience_norm"]
            * (1 + row["persuasion_norm"])
            * (1 + row["emotion_norm"])
            * (1 + row["moral_norm"])
            * (1 + alignment)
            * (1 - turnout_rate)
        )

        out["turnout_score"] = round(score, 4)
        out["salience"] = row["salience_score"]
        out["persuasion"] = row["persuasiveness_score"]
        out["emotion"] = row["emotion_score"]
        out["alignment"] = alignment

        results.append(out)

# ---------------------------
# Save Results
# ---------------------------

result_df = pd.DataFrame(results)
result_df.to_csv("data/turnout_opportunity_by_issue_nj.csv", index=False)
print("✅ Saved to data/turnout_opportunity_by_issue_nj.csv")
