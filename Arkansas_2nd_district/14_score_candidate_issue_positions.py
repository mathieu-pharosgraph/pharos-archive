# src/Arkansas_2nd_district/8_candidate_position_scoring_deepseek.py
import os
import re
import json
import math
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible
from tqdm import tqdm

# === Setup (env + client) ===
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"
REQUEST_TIMEOUT = 30  # seconds

# === Paths ===
POSITION_PATH   = Path("outputs/issue_position_clusters_ark_2nd.json")
RESPONSE_PATH   = Path("candidate_issue_responses_by_topic_ark_2nd.json")
CONTEXT_PATH    = Path("src/Arkansas_2nd_district/context_ark_2nd.jsonl")  # <- new: context packs
OUTPUT_PATH     = Path("outputs/candidate_position_scores_ark_2nd.json")
FAILED_LOG_PATH = Path("outputs/debug_failed_llm_outputs_ark_2nd.json")

# === Load Data ===
with POSITION_PATH.open() as f:
    issue_position_map = json.load(f)

with RESPONSE_PATH.open() as f:
    candidate_issue_responses = json.load(f)

# Load optional context packs: (candidate, issue|None) -> {context_bio, context_points}
context_index = {}
if CONTEXT_PATH.exists():
    with CONTEXT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                key = (rec.get("candidate"), rec.get("issue"))
                prior = context_index.get(key)
                if not prior or len(rec.get("context_points", [])) > len(prior.get("context_points", [])):
                    context_index[key] = rec
            except Exception:
                pass

# === Utility ===
def remove_name_references(text: str) -> str:
    # naive person-name replacement → "the candidate"
    return re.sub(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", "the candidate", text or "")

def safe_json_parse(content: str):
    """Parse top-level JSON array if possible; otherwise try a non-greedy array match."""
    if not content:
        return None
    content = content.strip()
    try:
        if content.startswith("[") and content.endswith("]"):
            return json.loads(content)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\[[\s\S]*?\]", content)  # non-greedy first array
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None

def compute_informativeness(scores, k_expected: int) -> float:
    """Coverage weight in [0,1]. More non-zero evidence → higher weight."""
    if not scores:
        return 0.0
    nonzero = sum(1 for s in scores if s > 0)
    cov = nonzero / max(1, k_expected)         # coverage of provided labels
    mag = sum(scores) / (len(scores) or 1)     # average magnitude (0..1)
    return max(0.2, min(1.0, 0.5*cov + 0.5*mag))  # never below 0.2 if any evidence


def get_context_points(candidate: str, issue: str):
    rec = context_index.get((candidate, issue)) or context_index.get((candidate, None))
    pts = rec.get("context_points") if rec else []
    # dedupe, keep first 8
    seen, out = set(), []
    for p in (pts or []):
        if isinstance(p, str) and p.strip() and p not in seen:
            seen.add(p); out.append(p.strip())
        if len(out) >= 8:
            break
    return out

# === Prompt builders ===
def build_scoring_prompt(candidate_response: str, positions: list, issue: str, ctx_points: list[str]) -> str:
    neutral_response = remove_name_references(candidate_response)
    descriptions = "\n".join([
        f"[{i+1}] {pos.get('cluster_label','').strip()}: {pos.get('cluster_summary','').strip()}"
        for i, pos in enumerate(positions)
    ])
    allowed_labels = [pos.get("cluster_label","").strip() for pos in positions if pos.get("cluster_label")]

    ctx_block = ""
    if ctx_points:
        ctx_block = "CONTEXT bullets (use if relevant):\n" + "\n".join(f"- {p}" for p in ctx_points) + "\n\n"

    return (
        f"You are assessing a political candidate's alignment with different policy positions on the issue of '{issue}'.\n"
        f"{ctx_block}"
        f"Below is a candidate's response (neutralized):\n\n"
        f"{neutral_response}\n\n"
        f"Here are known clustered policy positions on this issue:\n"
        f"{descriptions}\n\n"
        "Rules:\n"
        "- Output a JSON list; each object corresponds to one of the listed positions.\n"
        "- Use only these exact labels in 'label': " + ", ".join(f'"{l}"' for l in allowed_labels) + "\n"
        "- For each position, set 'alignment_score' in [0,1]. If no evidence, set 0.\n"
        "- 'ideological_cluster' must be one of: 'progressive', 'centrist', 'conservative'.\n\n"
        "Return JSON ONLY in this exact format:\n"
        "[\n"
        "  {\n"
        '    "label": "<one of the provided labels>",\n'
        '    "alignment_score": 0.75,\n'
        '    "ideological_cluster": "centrist"\n'
        "  }\n"
        "]"
    )

def build_strict_prompt(candidate_response: str, positions: list, issue: str, ctx_points: list[str]) -> str:
    # same as above but explicitly requires a row for each provided label
    neutral_response = remove_name_references(candidate_response)
    descriptions = "\n".join([
        f"[{i+1}] {pos.get('cluster_label','').strip()}: {pos.get('cluster_summary','').strip()}"
        for i, pos in enumerate(positions)
    ])
    allowed_labels = [pos.get("cluster_label","").strip() for pos in positions if pos.get("cluster_label")]

    ctx_block = ""
    if ctx_points:
        ctx_block = "CONTEXT bullets (use if relevant):\n" + "\n".join(f"- {p}" for p in ctx_points) + "\n\n"

    return (
        f"You are assessing alignment on '{issue}'.\n"
        f"{ctx_block}"
        f"Candidate response (neutralized):\n{neutral_response}\n\n"
        f"Positions:\n{descriptions}\n\n"
        "Output a JSON list that includes **every** provided label (one object per label). "
        "If evidence is absent for a label, set alignment_score=0. Use only:\n"
        + ", ".join(f'"{l}"' for l in allowed_labels) + "\n\n"
        "Format:\n"
        "[{\"label\":\"<provided label>\",\"alignment_score\":0.0,\"ideological_cluster\":\"centrist\"}]"
    )

# === Retry helpers ===
class RateLimited(Exception): pass
class TransientLLMError(Exception): pass

def _classify_exc(e: Exception):
    # Treat httpx/httpcore timeouts as transient
    if e.__class__.__name__ in {"ReadTimeout", "ConnectTimeout", "WriteTimeout"}:
        raise TransientLLMError(str(e))
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try:
        s = int(status) if status is not None else None
    except Exception:
        s = None
    if s == 429:
        raise RateLimited(str(e))
    if s is not None and 500 <= s < 600:
        raise TransientLLMError(str(e))
    raise e

@retry(
    wait=wait_exponential(min=1, max=10),
    stop=stop_after_attempt(4),
    retry=retry_if_exception_type((RateLimited, TransientLLMError)),
    reraise=True,
)
def call_llm(prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Return ONLY valid JSON (list of objects). No markdown, no commentary."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=550,       # DeepSeek uses max_tokens
            timeout=REQUEST_TIMEOUT,  # <-- important to avoid hangs
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)

# === Main Loop ===
results = {}
failed = {}

for candidate, issues in tqdm(candidate_issue_responses.items(), desc="Candidates"):
    results[candidate] = {}
    for issue, response in (issues or {}).items():
        positions = issue_position_map.get(issue, [])
        if not positions:
            results[candidate][issue] = {}
            continue

        # If response is short, try to synthesize a minimal neutral text from context bullets
        text = (response or "").strip()
        ctx_points = get_context_points(candidate, issue)
        if len(text) < 50 and ctx_points:
            text = " ".join(ctx_points)[:1200]

        # Still too short? skip but record reason
        if len(text) < 50:
            print(f"⚠️ Skipping {candidate} on {issue}: uninformative or too short")
            failed[(candidate, issue)] = "uninformative_or_missing_response"
            results[candidate][issue] = {}
            continue

        prompt = build_scoring_prompt(text, positions, issue, ctx_points)

        try:
            raw = call_llm(prompt)
            parsed = safe_json_parse(raw)

            # Strict retry if parse failed
            if not parsed:
                strict_prompt = build_strict_prompt(text, positions, issue, ctx_points)
                raw2 = call_llm(strict_prompt)
                parsed = safe_json_parse(raw2)

            if not parsed:
                print(f"⚠️ Empty or malformed output for {candidate} on {issue}:\n{(raw or '')[:500]}")
                failed[(candidate, issue)] = (raw or "<empty>")
                results[candidate][issue] = {}
                continue

            # Fallback score dict with zeros
            all_labels = [pos["cluster_label"] for pos in positions]
            score_dict = {label: 0.0 for label in all_labels}

            # Build raw scores from parsed entries
            raw_scores = {}
            for entry in parsed:
                if isinstance(entry, dict) and "label" in entry and "alignment_score" in entry:
                    try:
                        raw_scores[str(entry["label"]).strip()] = float(entry["alignment_score"])
                    except Exception:
                        pass

            scores_list = list(raw_scores.values())
            informativeness = compute_informativeness(scores_list, k_expected=len(all_labels))

            score_dict = {}
            for label in all_labels:
                base = raw_scores.get(label, 0.0)
                score_dict[label] = round(base * informativeness, 4)   # preserves structure; never wipes to 0 unless base=0

            results[candidate][issue] = score_dict

        except Exception as e:
            print(f"❌ Error scoring {candidate} on {issue}: {e}")
            failed[(candidate, issue)] = str(e)
            results[candidate][issue] = {}

# === Save ===
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

FAILED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
with FAILED_LOG_PATH.open("w", encoding="utf-8") as f:
    json.dump({f"{k[0]} | {k[1]}": v for k, v in failed.items()}, f, indent=2, ensure_ascii=False)

print(f"✅ Saved scores to {OUTPUT_PATH}")
print(f"🧪 Logged {len(failed)} failed items to {FAILED_LOG_PATH}")
