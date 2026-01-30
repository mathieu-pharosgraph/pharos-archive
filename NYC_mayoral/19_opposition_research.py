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
CANDIDATE_ISSUE_PATH = Path("candidate_issue_responses_by_topic_nyc.json")
PRECINCT_SCORE_PATH = Path("output/precinct_candidate_scores_from_alignment_softmax_nyc.csv")
OUTPUT_PATH = Path("outputs/opposition_research_analysis_nyc.jsonl")

# === Load Data ===
with CANDIDATE_ISSUE_PATH.open() as f:
    issue_data = json.load(f)

precinct_scores = pd.read_csv(PRECINCT_SCORE_PATH)

# Add county_name by merging with census data
census = pd.read_csv("outputs/block_level_census_voting_ny.csv")
census["precinct"] = census["block_group"].astype(str)
precinct_scores["precinct"] = precinct_scores["precinct"].astype(str)

# Merge county name
precinct_scores = precinct_scores.merge(
    census[["precinct", "county"]],
    on="precinct",
    how="left"
).rename(columns={"county": "county_name"})

candidates = list(issue_data.keys())
all_issues = set()
for issues in issue_data.values():
    all_issues.update(issues.keys())


def format_prompt(cand_a: str, cand_b: str, issue: str, res_a: str, res_b: str) -> str:
    return (
        f"Compare the following positions on the issue of {issue} from two New York City Mayoral candidates.\n"
        f"Candidate: {cand_a}\n"
        f"{res_a.strip() or '[No substantive response available]'}\n\n"
        f"Candidate: {cand_b}\n"
        f"{res_b.strip() or '[No substantive response available]'}\n\n"
        "If either response is empty, vague, or lacks substantive content (e.g., 'unknown', 'NA'), respond with:\n"
        "{'attack_line': '', 'justification': 'Insufficient information to formulate a valid attack line.'}\n\n"
        "Otherwise, return:\n"
        "1. Key differences\n"
        "2. Contradictions or inconsistencies\n"
        "3. Moral hypocrisy\n"
        f"4. Suggested attack line by {cand_b} against {cand_a} — avoid contradicting {cand_b}'s own stance. "
        "Return format: {'attack_line': '...', 'justification': '...'}"
    )




def get_voter_block_risks(candidate: str, issue: str) -> str:
    subset = precinct_scores[precinct_scores["candidate"] == candidate]
    if subset.empty:
        return "No voter block alignment risks detected."

    low_blocks = subset[subset["softmax_score"] < 0.4]


    if low_blocks.empty:
        return "Strong alignment across key voter blocks."

    counties = low_blocks["county_name"].value_counts().head(3).index.tolist()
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
