import pandas as pd
import json
import ast
from pathlib import Path

# === Paths ===
ALIGNMENT_PARQUET = "src/Colorado/Colorado-Gubernatorial/data/co/block_issue_alignment_co.parquet"
CANDIDATE_SCORES_JSON = "src/Colorado/Colorado-Gubernatorial/data/co/candidate_position_scores_co.json"
ATTACK_LINES_JSON = "src/Colorado/Colorado-Gubernatorial/data/co/opposition_attack_lines_co.json"

ALIGNMENT_FLAT_PARQUET = "src/Colorado/Colorado-Gubernatorial/data/co/block_issue_alignment_co_flat.parquet"
CANDIDATE_SCORES_FLAT_PARQUET = "src/Colorado/Colorado-Gubernatorial/data/co/candidate_position_scores_co_flat.parquet"
ATTACK_LINES_FLAT_PARQUET = "src/Colorado/Colorado-Gubernatorial/data/co/opposition_attack_lines_co_flat.parquet"

Path("data/nyc").mkdir(parents=True, exist_ok=True)

# === Flatten 1: Block-level alignment data ===
print("🔄 Flattening alignment data...")
df_align = pd.read_parquet(ALIGNMENT_PARQUET)
alignment_rows = []

for _, row in df_align.iterrows():
    county = row["county"]
    precinct = row["precinct"]
    sal_dict = row.get("issue_salience", {})
    pos_dict = row.get("issue_position_support", {})

    sorted_issues = sorted(sal_dict.items(), key=lambda x: x[1], reverse=True)
    for rank, (issue, sal_score) in enumerate(sorted_issues, 1):
        positions = pos_dict.get(issue, {})
        for position_label, position_score in positions.items():
            alignment_rows.append({
                "county": county,
                "precinct": precinct,
                "issue": issue,
                "salience": sal_score,
                "salience_rank": rank,
                "position_label": position_label,
                "position_score": position_score
            })

df_alignment_flat = pd.DataFrame(alignment_rows)
df_alignment_flat.to_parquet(ALIGNMENT_FLAT_PARQUET, index=False)
print(f"✅ Saved {len(df_alignment_flat)} alignment rows to {ALIGNMENT_FLAT_PARQUET}")

# === Flatten 2: Candidate position scores ===
print("🔄 Flattening candidate scores...")
with open(CANDIDATE_SCORES_JSON, "r") as f:
    raw_scores = json.load(f)

candidate_rows = []

for candidate, issues in raw_scores.items():
    for issue, positions in issues.items():
        for position_label, position_score in positions.items():
            candidate_rows.append({
                "candidate": candidate,
                "issue": issue,
                "position_label": position_label,
                "position_score": position_score
            })

df_candidate_flat = pd.DataFrame(candidate_rows)
df_candidate_flat.to_parquet(CANDIDATE_SCORES_FLAT_PARQUET, index=False)
print(f"✅ Saved {len(df_candidate_flat)} candidate score rows to {CANDIDATE_SCORES_FLAT_PARQUET}")

# === Flatten 3: Opposition attack lines ===
print("🔄 Flattening opposition attack lines...")
with open(ATTACK_LINES_JSON, "r") as f:
    raw_attacks = json.load(f)

attack_rows = []

for row in raw_attacks:
    attacker = row.get("attacker", "").strip().lower()
    target = row.get("target", "").strip().lower()
    issue = row.get("issue", "").strip().lower()
    response = row.get("response", "")
    attack_line = "—"

    if isinstance(response, str):
        try:
            parsed = ast.literal_eval(response)
            if isinstance(parsed, dict):
                attack_line = parsed.get("attack_line", "—")
            else:
                attack_line = parsed
        except Exception:
            attack_line = response

    attack_rows.append({
        "attacker": attacker,
        "target": target,
        "issue": issue,
        "attack_line": attack_line
    })

df_attacks_flat = pd.DataFrame(attack_rows)
df_attacks_flat.to_parquet(ATTACK_LINES_FLAT_PARQUET, index=False)
print(f"✅ Saved {len(df_attacks_flat)} attack lines to {ATTACK_LINES_FLAT_PARQUET}")
