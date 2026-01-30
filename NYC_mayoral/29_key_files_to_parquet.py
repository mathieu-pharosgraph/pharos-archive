import pandas as pd
from pathlib import Path

# === Define path ===
DATA_DIR = Path("src/Colorado/Colorado-Gubernatorial/data/nyc")  # adjust to match your folder
FILES_TO_CONVERT = [
    "block_issue_alignment_nyc.json",
    "looker_export_nyc.csv",
    "opposition_attack_lines_nyc.json",
    "precinct_candidate_scores_composite_nyc.csv",
    "precinct_candidate_scores_with_confidence_nyc.csv",
    "responses_gpt4_nyc.jsonl",
    "candidate_moral_salience_by_group_nyc.csv",
    "candidate_moral_foundation_matrix_by_group_nyc.json",
    "sociodemo_scores_by_section_nyc.json",
    "enriched_structured_insights_nyc.jsonl",
    "framing_narratives_enriched_nyc.jsonl",
    "candidate_position_scores_nyc.json",
]

# === Convert files ===
for filename in FILES_TO_CONVERT:
    path = DATA_DIR / filename
    out_path = path.with_suffix(".parquet")

    try:
        if path.suffix == ".csv":
            df = pd.read_csv(path)
        elif path.suffix == ".jsonl":
            df = pd.read_json(path, lines=True)
        elif path.suffix == ".json":
            df = pd.read_json(path)
        else:
            print(f"❌ Unsupported format: {path.name}")
            continue

        df.to_parquet(out_path, index=False)
        print(f"✅ Converted {path.name} → {out_path.name}")

    except Exception as e:
        print(f"⚠️ Failed to convert {path.name}: {e}")
