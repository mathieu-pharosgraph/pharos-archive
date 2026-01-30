import json
import time
import os
from pathlib import Path
from src.llm_clients import generate_response

# --- Settings ---
INPUT_PATH = "prompt_grid_nyc.jsonl"
OUTPUT_PATH = "responses_gpt4_nyc.jsonl"
MODEL_NAME = "gpt-4"
PROVIDER = "openai"

# --- Read prompts ---
with open(INPUT_PATH, "r") as f:
    prompts = [json.loads(line) for line in f]

# --- Prepare output ---
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
if Path(OUTPUT_PATH).exists():
    with open(OUTPUT_PATH, "r") as f:
        completed = {json.loads(line)['prompt'] for line in f}
else:
    completed = set()

# --- Run prompts ---
with open(OUTPUT_PATH, "a") as out_f:
    for item in prompts:
        if item["prompt"] in completed:
            continue  # skip already done

        try:
            response_text = generate_response(
                item["prompt"],
                provider=PROVIDER,
                model=MODEL_NAME
            )
            item["model"] = MODEL_NAME
            item["provider"] = PROVIDER
            item["response"] = response_text
            item["timestamp"] = time.time()
            out_f.write(json.dumps(item) + "\n")
            out_f.flush()
            print(f"✓ {item['candidate']} on {item['issue']} ({item['prompt_type']})")

        except Exception as e:
            print(f"⚠️ Error for {item['candidate']} on {item['issue']}: {e}")
