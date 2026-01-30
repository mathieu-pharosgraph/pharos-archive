import pandas as pd
import json

# List of .jsonl files to convert
files = [
    "framing_narratives_enriched.jsonl",
    "framing_contrast.jsonl",
    "analyzed_responses.jsonl",
    "responses_gpt4.jsonl"
]

# Convert each JSONL to CSV
for fname in files:
    try:
        # Read line-by-line and parse
        with open(fname, "r") as f:
            records = [json.loads(line) for line in f if line.strip()]
        
        df = pd.DataFrame(records)
        csv_name = fname.replace(".jsonl", ".csv")
        df.to_csv(csv_name, index=False)
        print(f"✅ Converted {fname} → {csv_name}")
    
    except Exception as e:
        print(f"❌ Failed to convert {fname}: {e}")
