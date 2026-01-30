import json
import re
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
import math

# === Setup ===
load_dotenv()
client = OpenAI()

# === Paths ===
POSITION_PATH = Path("outputs/issue_position_clusters_nyc.json")
RESPONSE_PATH = Path("candidate_issue_responses_by_topic_nyc.json")
OUTPUT_PATH = Path("outputs/candidate_position_scores_nyc.json")
FAILED_LOG_PATH = Path("outputs/debug_failed_llm_outputs_nyc.json")

# === Load Data ===
with POSITION_PATH.open() as f:
    issue_position_map = json.load(f)

with RESPONSE_PATH.open() as f:
    candidate_issue_responses = json.load(f)

# === Utility ===
def remove_name_references(text: str) -> str:
    return re.sub(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", "the candidate", text)

def safe_json_parse(content: str):
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"(\[\s*{.*?}\s*\])", content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        return None

# === Prompt ===
def build_scoring_prompt(candidate_response: str, positions: list, issue: str) -> str:
    neutral_response = remove_name_references(candidate_response)
    descriptions = "\n".join([
        f"[{i+1}] {pos['cluster_label']}: {pos['cluster_summary']}" for i, pos in enumerate(positions)
    ])
    return (
        f"You are assessing a political candidate's alignment with different policy positions on the issue of '{issue}'.\n"
        f"Below is a candidate's response (neutralized):\n\n"
        f"{neutral_response}\n\n"
        f"Here are known clustered policy positions on this issue:\n"
        f"{descriptions}\n\n"
        f"For each position, assign a score from 0 to 1 indicating how closely the candidate aligns with it.\n"
        f"Also assign a political category label to each position: 'progressive', 'centrist', or 'conservative'.\n\n"
        f"Return your answer in this JSON format:\n"
        f"[\n"
        f"  {{\n"
        f"    \"label\": \"...\",\n"
        f"    \"alignment_score\": 0.75,\n"
        f"    \"ideological_cluster\": \"centrist\"\n"
        f"  }}\n"
        f"]"
    )

# === Main Loop ===
results = {}
failed = {}

for candidate, issues in tqdm(candidate_issue_responses.items(), desc="Candidates"):
    results[candidate] = {}
    for issue, response in issues.items():
        # Skip uninformative responses
        if not isinstance(response, str) or len(response.strip()) < 50:
            print(f"⚠️ Skipping {candidate} on {issue}: uninformative or too short")
            failed[(candidate, issue)] = "uninformative_or_missing_response"
            results[candidate][issue] = {}
            continue

        if issue not in issue_position_map:
            continue
        positions = issue_position_map[issue]
        prompt = build_scoring_prompt(response, positions, issue)

        try:
            reply = client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            content = reply.choices[0].message.content.strip()
            parsed = safe_json_parse(content)
            if not parsed:
                print(f"⚠️ Empty or malformed output for {candidate} on {issue}:")
                print(content[:500])
                failed[(candidate, issue)] = content
                results[candidate][issue] = {}
                continue

            def compute_informativeness(scores: list[float]) -> float:
                total = sum(scores)
                if total == 0:
                    return 0.0
                probs = [s / total for s in scores]
                entropy = -sum(p * math.log(p + 1e-8) for p in probs if p > 0)
                max_entropy = math.log(len(probs))
                return 1 - (entropy / max_entropy) if max_entropy > 0 else 0.0

            # Fallback score dict with zeros
            all_labels = [pos["cluster_label"] for pos in positions]
            score_dict = {label: 0.0 for label in all_labels}

            if parsed:
                raw_scores = {entry["label"]: entry["alignment_score"] for entry in parsed if "label" in entry and "alignment_score" in entry}
                scores_list = list(raw_scores.values())
                informativeness = compute_informativeness(scores_list)

                for label in all_labels:
                    score = raw_scores.get(label, 0.0)
                    score_dict[label] = round(score * informativeness, 4)

            results[candidate][issue] = score_dict

        except Exception as e:
            print(f"❌ Error scoring {candidate} on {issue}: {e}")
            failed[(candidate, issue)] = str(e)
            results[candidate][issue] = {}

# === Save ===
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w") as f:
    json.dump(results, f, indent=2)

with FAILED_LOG_PATH.open("w") as f:
    json.dump({f"{k[0]} | {k[1]}": v for k, v in failed.items()}, f, indent=2)

print(f"✅ Saved scores to {OUTPUT_PATH}")
print(f"🧪 Logged {len(failed)} failed items to {FAILED_LOG_PATH}")
