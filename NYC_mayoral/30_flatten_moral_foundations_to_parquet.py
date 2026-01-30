import pandas as pd
import json
from pathlib import Path

INPUT_JSON_OR_PARQUET = "src/Colorado/Colorado-Gubernatorial/data/nyc/candidate_moral_foundation_matrix_by_group_nyc.parquet"
OUTPUT_PARQUET = "src/Colorado/Colorado-Gubernatorial/data/nyc/candidate_moral_foundation_matrix_by_group_nyc_flat.parquet"

def flatten_moral_data(path):
    # Load the original nested data
    df_raw = pd.read_parquet(path)

    records = []
    for _, entry in df_raw.iterrows():
        candidate = entry["candidate"]
        group = entry["group"]
        scores = entry.get("scores", {})
        if isinstance(scores, dict):
            for foundation, fdata in scores.items():
                if isinstance(fdata, dict):
                    records.append({
                        "candidate": candidate,
                        "group": group,
                        "foundation": foundation,
                        "score": fdata.get("score", 0),
                        "justification": fdata.get("justification", "")
                    })

    return pd.DataFrame(records)

if __name__ == "__main__":
    print(f"🔄 Flattening: {INPUT_JSON_OR_PARQUET}")
    df_flat = flatten_moral_data(INPUT_JSON_OR_PARQUET)
    print(f"✅ Records extracted: {len(df_flat)}")

    Path(OUTPUT_PARQUET).parent.mkdir(parents=True, exist_ok=True)
    df_flat.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"✅ Saved to: {OUTPUT_PARQUET}")
