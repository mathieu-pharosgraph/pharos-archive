import json
import csv
import os

INPUT_PATH = "analyzed_with_roles_ark_2nd.jsonl"
AFFINITY_DIR = "issue_topic_affinities_ark_2nd"
OUTPUT_PATH = "looker_export_ark_2nd.csv"

fields = [
    "candidate", "issue", "prompt_type", "model", "provider",
    "matched_frames_lexical", "matched_frames_semantic",
    "matched_moral_foundations_lexical", "matched_moral_foundations_semantic",
    "matched_frames_lexical_scores", "matched_moral_foundations_lexical_scores",
    "matched_frames_semantic_scores", "matched_moral_foundations_semantic_scores",
    "salience_mentions", "salience_similarity_positive", "salience_similarity_negative", "salience_score",
    "refined_role_label", "refined_role_justification", "response"
]

# Load main annotated responses
with open(INPUT_PATH) as f:
    records = [json.loads(line) for line in f]

# Load and merge affinity scores
affinity_map = {}
for fname in os.listdir(AFFINITY_DIR):
    if not fname.endswith("_affinities.jsonl"):
        continue
    with open(os.path.join(AFFINITY_DIR, fname)) as f:
        for line in f:
            r = json.loads(line)
            key = (r["candidate"], r["issue"], r["prompt_type"])
            affinity_map[key] = r.get("issue_topic_affinities", {})

# Output combined CSV
with open(OUTPUT_PATH, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields + ["issue_topic_affinities"])
    writer.writeheader()
    for rec in records:
        row = {key: rec.get(key, "") for key in fields}

        # Flatten list fields
        for k in [
            "matched_frames_lexical", "matched_frames_semantic",
            "matched_moral_foundations_lexical", "matched_moral_foundations_semantic"
        ]:
            row[k] = ", ".join(row[k]) if isinstance(row[k], list) else row[k]

        # Flatten score dictionaries
        for k in [
            "matched_frames_lexical_scores", "matched_moral_foundations_lexical_scores",
            "matched_frames_semantic_scores", "matched_moral_foundations_semantic_scores"
        ]:
            val = rec.get(k, {})
            if isinstance(val, dict):
                row[k] = json.dumps(val)
            else:
                row[k] = "{}"

        # Coerce salience values
        row["salience_score"] = float(rec.get("salience_score", 0)) if rec.get("salience_score") else 0
        row["salience_mentions"] = int(rec.get("salience_mentions", 0)) if rec.get("salience_mentions") else 0

        key = (rec.get("candidate"), rec.get("issue"), rec.get("prompt_type"))
        row["issue_topic_affinities"] = json.dumps(affinity_map.get(key, {}))

        writer.writerow(row)

print(f"✅ Exported {len(records)} rows to Looker-compatible CSV: {OUTPUT_PATH}")
