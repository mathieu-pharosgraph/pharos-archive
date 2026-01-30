import pandas as pd
from pathlib import Path
import json

# === CONFIG ===
FILES_TO_CONVERT = {
    "looker_export_nj.csv": "looker_export_nj.parquet",
    "precinct_candidate_scores_blended.csv": "precinct_candidate_scores_blended.parquet",
    "precinct_candidate_scores_with_confidence_nj.csv": "precinct_candidate_scores_with_confidence_nj.parquet",
    "block_level_census_voting.csv": "block_level_census_voting.parquet",
    "responses_gpt4_nj.jsonl": "responses_gpt4_nj.parquet",
    "enriched_structured_insights_nj.jsonl": "enriched_structured_insights_nj.parquet",
}

DATA_DIR = Path("src/Colorado/Colorado-Gubernatorial/data/new_jersey")

def convert_csv_to_parquet(csv_file, parquet_file):
    df = pd.read_csv(DATA_DIR / csv_file)
    df.to_parquet(DATA_DIR / parquet_file, index=False)
    print(f"✅ Converted {csv_file} → {parquet_file}")

def convert_jsonl_to_parquet(jsonl_file, parquet_file):
    rows = []
    with open(DATA_DIR / jsonl_file) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except:
                continue
    df = pd.DataFrame(rows)
    df.to_parquet(DATA_DIR / parquet_file, index=False)
    print(f"✅ Converted {jsonl_file} → {parquet_file}")

def main():
    for src, dest in FILES_TO_CONVERT.items():
        if src.endswith(".csv"):
            convert_csv_to_parquet(src, dest)
        elif src.endswith(".jsonl"):
            convert_jsonl_to_parquet(src, dest)

if __name__ == "__main__":
    main()
