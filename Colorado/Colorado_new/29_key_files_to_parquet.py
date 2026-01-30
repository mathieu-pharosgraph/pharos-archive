import pandas as pd
import json
from pathlib import Path

# === Define path ===
DATA_DIR = Path("src/Colorado/Colorado-Gubernatorial/data/co")
FILES_TO_CONVERT = [
    "block_issue_alignment_co.json",
    "looker_export_co.csv",
    "opposition_attack_lines_co.json",
    "precinct_candidate_scores_composite_co.csv",
    "precinct_candidate_scores_with_confidence_co.csv",
    "responses_gpt4_co.jsonl",
    "candidate_moral_salience_by_group_co.csv",
    "candidate_moral_foundation_matrix_by_group_co.json",
    "sociodemo_scores_by_section_co.json",
    "enriched_structured_insights_co.jsonl",
    "framing_narratives_enriched_co.jsonl",
    "candidate_position_scores_co.json",
]

# === Convert files ===
for filename in FILES_TO_CONVERT:
    path = DATA_DIR / filename
    out_path = path.with_suffix(".parquet")

    try:
        # Special case: candidate_position_scores_co.json
        if filename == "candidate_position_scores_co.json":
            with open(path) as f:
                raw = json.load(f)

            rows = []
            for candidate, issue_map in raw.items():
                if not isinstance(issue_map, dict):
                    continue
                for issue, cluster_scores in issue_map.items():
                    if not cluster_scores:
                        rows.append({
                            "candidate": candidate,
                            "issue": issue,
                            "cluster": "_empty",
                            "score": None
                        })
                    else:
                        for cluster, score in cluster_scores.items():
                            rows.append({
                                "candidate": candidate,
                                "issue": issue,
                                "cluster": cluster,
                                "score": score
                            })

            df = pd.DataFrame(rows)
            df.to_parquet(out_path, index=False)
            print(f"✅ Converted {path.name} → {out_path.name}")
            continue  # skip final write below

        # General case handling
        if path.suffix == ".csv":
            df = pd.read_csv(path)
        elif path.suffix == ".jsonl":
            df = pd.read_json(path, lines=True)
        elif path.suffix == ".json":
            df = pd.read_json(path)

            # Special case: sociodemo_scores_by_section_co.json
            if filename == "sociodemo_scores_by_section_co.json":
                def clean_score_field(x):
                    if isinstance(x, dict):
                        return x
                    try:
                        return json.loads(x)
                    except:
                        return None

                df["scores"] = df["scores"].apply(clean_score_field)
                df = df[df["scores"].apply(lambda x: isinstance(x, dict))].reset_index(drop=True)

        else:
            print(f"❌ Unsupported format: {path.name}")
            continue

        df.to_parquet(out_path, index=False)
        print(f"✅ Converted {path.name} → {out_path.name}")

    except Exception as e:
        print(f"⚠️ Failed to convert {path.name}: {e}")
