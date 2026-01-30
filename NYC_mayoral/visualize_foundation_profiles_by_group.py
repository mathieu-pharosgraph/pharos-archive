# visualize_foundation_profiles_by_group.py

import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# === Config ===
INPUT_PATH = "outputs/candidate_moral_foundation_matrix_by_group_nyc.json"
FOUNDATION_ORDER = ["care", "harm", "fairness", "cheating", "loyalty", "betrayal", "authority", "subversion", "sanctity", "degradation"]

# === Load JSON ===
if not Path(INPUT_PATH).exists():
    raise FileNotFoundError(f"❌ File not found: {INPUT_PATH}")

with open(INPUT_PATH) as f:
    records = json.load(f)

# === Flatten into DataFrame ===
rows = []
for rec in records:
    candidate = rec["candidate"]
    group = rec["group"]
    for foundation, val in rec["scores"].items():
        rows.append({
            "candidate": candidate,
            "group": group,
            "foundation": foundation,
            "score": val.get("score", 0)
        })

df = pd.DataFrame(rows)

# === Optional: Filter to one candidate at a time
candidates = df["candidate"].unique().tolist()
print("Available candidates:", candidates)

# === Plot: Heatmap per candidate
for cand in candidates:
    sub = df[df["candidate"] == cand]
    pivot = sub.pivot(index="group", columns="foundation", values="score").fillna(0)
    pivot = pivot[FOUNDATION_ORDER] if all(f in pivot.columns for f in FOUNDATION_ORDER) else pivot

    plt.figure(figsize=(12, max(6, 0.4 * len(pivot))))
    sns.heatmap(pivot, annot=True, cmap="coolwarm", center=0, fmt=".0f", linewidths=0.5)
    plt.title(f"Moral Foundation Scores by Group: {cand.title()}")
    plt.xlabel("Moral Foundation")
    plt.ylabel("Socio-Demo Group")
    plt.tight_layout()
    plt.show()
