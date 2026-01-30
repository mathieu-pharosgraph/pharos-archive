import pandas as pd
import json

with open("framing_narratives_enriched_nyc.jsonl") as f:
    records = [json.loads(line) for line in f if json.loads(line).get("prompt_type") == "framing"]

df = pd.DataFrame(records)
print(df[df["candidate"] == "andrew cuomo"].iloc[0])
