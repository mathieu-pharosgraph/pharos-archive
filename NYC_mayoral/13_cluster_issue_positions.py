import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# === Setup ===
load_dotenv()
client = OpenAI()

# === Paths ===
INPUT_PATH = Path("outputs/issue_position_options_nyc.json")
OUTPUT_PATH = Path("outputs/issue_position_clusters_nyc.json")

# === Load data ===
with INPUT_PATH.open() as f:
    issue_position_map = json.load(f)

# === Prompt template ===
def build_clustering_prompt(issue: str, positions: list) -> str:
    descriptions = "\n".join([
        f"- {pos['label']}: {pos['summary']}" for pos in positions
    ])
    return (
        f"You are given a list of policy positions on the issue of '{issue}'.\n"
        f"Group these into 3 to 5 distinct clusters based on substantive similarities in policy goals.\n"
        f"For each cluster, return:\n"
        f"- cluster_label: e.g., 'progressive', 'centrist', 'conservative'\n"
        f"- cluster_summary: a short 1–2 sentence explanation\n"
        f"- includes: list of the original position labels in this cluster\n\n"
        f"Positions:\n{descriptions}\n\n"
        f"Return format:\n"
        f"[\n"
        f"  {{\n"
        f"    \"cluster_label\": \"...\",\n"
        f"    \"cluster_summary\": \"...\",\n"
        f"    \"includes\": [\"...\"]\n"
        f"  }}\n"
        f"]"
    )

# === Run clustering ===
clustered_outputs = {}

for issue, positions in issue_position_map.items():
    if not positions:
        continue
    print(f"\n⏳ Clustering positions for issue: {issue}")
    prompt = build_clustering_prompt(issue, positions)

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        parsed = json.loads(response.choices[0].message.content.strip())
        clustered_outputs[issue] = parsed
    except Exception as e:
        print(f"❌ Failed to cluster issue '{issue}': {e}")
        clustered_outputs[issue] = []

# === Save ===
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w") as f:
    json.dump(clustered_outputs, f, indent=2)

print(f"\n✅ Saved clustered issue positions to: {OUTPUT_PATH}")