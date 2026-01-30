import json
import time
import random
import pandas as pd
from openai import OpenAI, OpenAIError
from typing import Dict
from pathlib import Path
from dotenv import load_dotenv
import os

# === Load API key from .env ===
load_dotenv()
client = OpenAI()

# === Config ===
CANDIDATE_ISSUE_PATH = Path("candidate_issue_responses_by_topic.json")
PRECINCT_SCORE_PATH = Path("src/Colorado/Colorado-Gubernatorial/data/precinct_candidate_scores_with_confidence.csv")
OUTPUT_PATH = Path("outputs/opposition_research_analysis.jsonl")

# === Load Data ===
with CANDIDATE_ISSUE_PATH.open() as f:
    issue_data = json.load(f)

precinct_scores = pd.read_csv(PRECINCT_SCORE_PATH)

candidates = list(issue_data.keys())
all_issues = set()
for issues in issue_data.values():
    all_issues.update(issues.keys())


def format_prompt(cand_a: str, cand_b: str, issue: str, res_a: str, res_b: str) -> str:
    return (
        f"Compare the following positions on the issue of {issue} from two Colorado gubernatorial candidates. "
        "Identify contradictions or inconsistencies in their positions. Also assess any moral hypocrisy based "
        "on common moral foundations (e.g., fairness, care, loyalty).\n\n"
        f"Candidate A ({cand_a}):\n{res_a.strip()}\n\n"
        f"Candidate B ({cand_b}):\n{res_b.strip()}\n\n"
        "1. Key differences\n"
        "2. Contradictions or inconsistencies\n"
        "3. Moral hypocrisy\n"
        "4. Suggested attack line by Candidate B against Candidate A"
    )


def get_voter_block_risks(candidate: str, issue: str) -> str:
    subset = precinct_scores[(precinct_scores["candidate"] == candidate) & (precinct_scores["issue"] == issue)]
    if subset.empty:
        return "No voter block alignment risks detected."

    low_score_blocks = subset[subset["score"] < 0.4]
    if low_score_blocks.empty:
        return "Strong alignment across key voter blocks."

    counties = low_score_blocks["county_name"].value_counts().head(3).index.tolist()
    return f"{candidate} shows weak alignment with voter priorities in counties: {', '.join(counties)}."


def safe_chat_completion(prompt: str, max_retries: int = 6) -> str:
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return response.choices[0].message.content.strip()
        except OpenAIError as e:
            wait_time = 2 ** attempt + random.uniform(0.5, 1.5)
            print(f"Retry {attempt + 1}/{max_retries} after error: {e}. Waiting {wait_time:.1f}s...")
            time.sleep(wait_time)
    raise RuntimeError("Max retries exceeded for OpenAI call.")


def run_opposition_research(candidate_1: str, candidate_2: str, issue: str) -> Dict:
    response_1 = issue_data.get(candidate_1, {}).get(issue, "")
    response_2 = issue_data.get(candidate_2, {}).get(issue, "")
    if not response_1 or not response_2:
        return {"error": f"Missing response for issue '{issue}' from one or both candidates."}

    prompt = format_prompt(candidate_1, candidate_2, issue, response_1, response_2)
    output = safe_chat_completion(prompt)
    voter_risk = get_voter_block_risks(candidate_1, issue)

    return {
        "candidate_1": candidate_1,
        "candidate_2": candidate_2,
        "issue": issue,
        "analysis": output,
        "voter_block_risks": voter_risk
    }


# === Batch all candidate pairs over shared issues ===
results = []
for i, cand1 in enumerate(candidates):
    for cand2 in candidates[i+1:]:
        shared_issues = set(issue_data[cand1].keys()) & set(issue_data[cand2].keys())
        for issue in shared_issues:
            result = run_opposition_research(cand1, cand2, issue)
            results.append(result)
            with OUTPUT_PATH.open("a") as f:
                f.write(json.dumps(result) + "\n")
