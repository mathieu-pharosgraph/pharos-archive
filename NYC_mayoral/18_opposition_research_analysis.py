import json
import time
import random
from pathlib import Path
from openai import OpenAI, OpenAIError
from dotenv import load_dotenv
from itertools import combinations, product

# === Setup ===
load_dotenv()
client = OpenAI()

# === Paths ===
CANDIDATE_RESPONSES_PATH = Path("candidate_issue_responses_by_topic_nyc.json")
CANDIDATE_CLUSTERS_PATH = Path("outputs/candidate_position_scores_nyc.json")
CLUSTER_SUMMARY_PATH = Path("outputs/issue_position_clusters_nyc.json")
OUT_CONTRADICTIONS = Path("outputs/opposition_contradictions_nyc.json")
OUT_MORALS = Path("outputs/opposition_moral_inconsistencies_nyc.json")
OUT_ATTACKS = Path("outputs/opposition_attack_lines_nyc.json")

# === Load Data ===
with CANDIDATE_RESPONSES_PATH.open() as f:
    issue_responses = json.load(f)
with CANDIDATE_CLUSTERS_PATH.open() as f:
    cluster_scores = json.load(f)
with CLUSTER_SUMMARY_PATH.open() as f:
    cluster_map = json.load(f)

# === Helper: retry wrapper ===
def gpt_call(prompt: str, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return response.choices[0].message.content.strip()
        except (OpenAIError) as e:
            wait = 2 ** attempt + random.uniform(0.5, 1.5)
            print(f"Retry {attempt+1} after error: {e}. Waiting {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError("Max retries exceeded for GPT call")

def has_valid_issues(issues_dict):
    combined = " ".join([v.strip().lower() for v in issues_dict.values()])
    return not all(token in combined for token in ["na", "unknown", ""])

# === 1. Contradiction Analysis ===
contradictions = {}
for candidate, issues in issue_responses.items():
    print(f"\n--- {candidate} response tokens ---")
    print(json.dumps(issues, indent=2))
    if not has_valid_issues(issues):
        continue  # Skip low-signal candidate
    prompt = (
        f"You are an expert political analyst. Analyze the following candidate's positions on various issues.\n"
        f"Identify any internal contradictions or inconsistencies across issues.\n\n"
        f"Even if responses are moderate, cautious, or incomplete, identify potential contradictions or tensions across issues. Only return [] if absolutely no patterns or conflicts can be inferred.\n\n"
        f"Responses:\n" + "\n\n".join([f"{k}: {v}" for k, v in issues.items()]) + "\n\n"
        f"Return a list of contradictions or conflicting stances."
    )

    contradictions[candidate] = gpt_call(prompt)
    print(f"\n🔍 CONTRADICTIONS for {candidate}:\n{contradictions[candidate]}")

# === 2. Moral Inconsistency ===
moral_issues = {}
for candidate, issues in issue_responses.items():
    print(f"\n--- {candidate} response tokens ---")
    print(json.dumps(issues, indent=2))
    if not has_valid_issues(issues):
        continue  # Skip low-signal candidate
    prompt = (
        f"Analyze the candidate's issue stances for inconsistencies in underlying moral values (e.g., care, fairness, authority, loyalty).\n"
        f"Identify contradictions in values applied across different issues.\n\n"
        f"Even if responses are moderate, cautious, or incomplete, identify potential contradictions or tensions across issues. Only return [] if absolutely no patterns or conflicts can be inferred.\n\n"
        f"Responses:\n" + "\n\n".join([f"{k}: {v}" for k, v in issues.items()]) + "\n\n"
        f"Return a list of conflicting moral frames."
    )

    moral_issues[candidate] = gpt_call(prompt)
    print(f"\n🔍 MORAL INCONSISTENCIES for {candidate}:\n{moral_issues[candidate]}")

# === 3. Suggested Attack Lines (Directed A -> B) ===
attack_lines = []
candidates = list(issue_responses.keys())

for a, b in product(candidates, candidates):
    if a == b:
        continue
    a_issues = cluster_scores.get(a, {})
    b_issues = cluster_scores.get(b, {})

    shared_issues = set(a_issues.keys()) & set(b_issues.keys())

    for issue in shared_issues:
        a_clusters = a_issues[issue]
        b_clusters = b_issues[issue]
        if not a_clusters or not b_clusters:
            continue

        valid_a = {k: v for k, v in a_clusters.items() if isinstance(v, (int, float)) and v is not None}
        valid_b = {k: v for k, v in b_clusters.items() if isinstance(v, (int, float)) and v is not None}

        if not valid_a or not valid_b:
            continue

        top_a = max(valid_a, key=valid_a.get)
        top_b = max(valid_b, key=valid_b.get)


        if top_a == top_b:
            continue

        summary_a = next((x["cluster_summary"] for x in cluster_map[issue] if x["cluster_label"] == top_a), "")
        summary_b = next((x["cluster_summary"] for x in cluster_map[issue] if x["cluster_label"] == top_b), "")

        prompt = (
            f"{a} and {b} are candidates in the New Jersey gubernatorial race.\n"
            f"Issue: {issue}\n\n"
            f"{a} supports: {top_a}\nSummary: {summary_a}\n\n"
            f"{b} supports: {top_b}\nSummary: {summary_b}\n\n"
            f"Write a short, punchy attack line that {a} could use against {b}.\n"
            f"Avoid suggesting anything that would contradict {a}'s own stance.\n\n"
            f"Return format:\n{{\n  'attack_line': '...',\n  'justification': '...reasoning...'\n}}"
        )


        response = gpt_call(prompt)
        attack_lines.append({
            "attacker": a,
            "target": b,
            "issue": issue,
            "attacker_cluster": top_a,
            "target_cluster": top_b,
            "response": response
        })




# === Save ===
with OUT_CONTRADICTIONS.open("w") as f:
    json.dump(contradictions, f, indent=2)
with OUT_MORALS.open("w") as f:
    json.dump(moral_issues, f, indent=2)
with OUT_ATTACKS.open("w") as f:
    json.dump(attack_lines, f, indent=2)

print("✅ Saved contradictions, moral inconsistencies, and attack lines.")
