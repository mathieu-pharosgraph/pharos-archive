# src/Arkansas_2nd_district/6_issue_position_options_deepseek.py
import os, json, re
from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible

# ========= Env & client =========
ENV_PATH = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(ENV_PATH) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"

# ========= Paths =========
INPUT_PATH   = Path("candidate_issue_responses_by_topic_ark_2nd.json")  # {candidate: {issue: text}}
CONTEXT_PATH = Path("src/Arkansas_2nd_district/context_ark_2nd.jsonl")  # from 0_build_context_packs.py
OUTPUT_PATH  = Path("outputs/issue_position_options_ark_2nd.json")

# ========= Issue hints (explicit) =========
ISSUE_HINTS = {
    "Inflation and Cost of Living": [
        "inflation", "cost of living", "prices", "grocery prices", "gas prices",
        "household budgets", "wage growth", "supply chain", "consumer prices", "CPI"
    ],
    "Economic Development and Jobs": [
        "jobs", "job creation", "small business", "economic development", "workforce",
        "training", "apprenticeships", "manufacturing", "investment", "entrepreneurship"
    ],
    "National Debt and Fiscal Responsibility": [
        "national debt", "deficit", "balanced budget", "spending cuts", "entitlements",
        "fiscal responsibility", "budget caps", "debt ceiling", "waste fraud abuse", "PAYGO"
    ],
    "Healthcare Access and Costs": [
        "health care", "healthcare access", "premiums", "drug prices", "price transparency",
        "Medicare", "Medicaid", "rural hospitals", "telehealth", "preexisting conditions"
    ],
    "Immigration and Border Security": [
        "border security", "immigration reform", "asylum", "border wall", "E-Verify",
        "cartels", "human trafficking", "visa system", "deportation", "sanctuary cities"
    ],
    "Energy Policy and Production": [
        "energy production", "oil and gas", "natural gas", "nuclear", "renewables",
        "permits", "pipelines", "grid reliability", "EPA rules", "domestic energy"
    ],
    "Crime and Public Safety": [
        "crime", "public safety", "law enforcement", "policing", "violent crime",
        "fentanyl", "drug trafficking", "community policing", "bail reform", "prosecution"
    ],
    "Education Policy": [
        "education", "K-12", "school choice", "charter schools", "parents' rights",
        "curriculum", "teacher pay", "STEM", "workforce pipeline", "higher education"
    ],
    "Agriculture and Rural Development": [
        "farm bill", "USDA", "crop insurance", "ag exports", "rural broadband",
        "rural development", "livestock", "agriculture research", "farm credit", "biofuels"
    ],
    "Infrastructure": [
        "infrastructure", "roads and bridges", "highways", "airports", "rail",
        "water systems", "broadband", "ports", "IIJA", "permits"
    ],
    "Abortion and Reproductive Rights": [
        "abortion", "Roe v. Wade", "Dobbs", "reproductive rights", "exceptions",
        "women's health", "fetal heartbeat", "late-term", "parental consent", "contraception"
    ],
    "Gun Rights and Gun Control": [
        "Second Amendment", "gun rights", "gun control", "background checks", "red flag laws",
        "assault weapons", "concealed carry", "school safety", "firearm safety", "NICS"
    ],
    "Veterans' Affairs": [
        "veterans", "VA care", "PACT Act", "mental health", "PTSD",
        "benefits", "transition to civilian life", "homelessness", "TBI", "VA backlog"
    ],
    "Social Security and Medicare Solvency": [
        "Social Security", "Medicare", "trust fund", "solvency", "entitlement reform",
        "cost-of-living adjustment", "COLA", "means testing", "retirement age", "Part D"
    ],
    "Foreign Policy and International Conflict": [
        "foreign policy", "NATO", "Ukraine", "Israel", "Indo-Pacific",
        "China", "Iran", "sanctions", "defense spending", "alliances"
    ],
    "Taxes": [
        "taxes", "tax relief", "tax reform", "small business taxes", "corporate tax",
        "middle-class tax", "R&D credit", "child tax credit", "IRS", "marginal rates"
    ],
    "Election Integrity and Voting Rights": [
        "election integrity", "voter ID", "vote by mail", "absentee ballots", "audits",
        "HAVA", "Voting Rights Act", "gerrymandering", "redistricting", "campaign finance"
    ],
    "Technology and Artificial Intelligence (AI) Regulation": [
        "technology policy", "AI", "artificial intelligence", "data privacy", "content moderation",
        "Section 230", "cybersecurity", "chips", "semiconductors", "misinformation"
    ],
    "Water and Environmental Conservation": [
        "water quality", "clean water", "EPA", "conservation", "watersheds",
        "flood mitigation", "drought", "wetlands", "Arkansas River", "environmental permits"
    ],
    "Political Polarization and Bipartisanship": [
        "bipartisanship", "civility", "cross-aisle cooperation", "gridlock", "governance",
        "committee work", "regular order", "compromise", "problem solvers", "unity"
    ],
}

# ========= Load data =========
with INPUT_PATH.open("r", encoding="utf-8") as f:
    candidate_data = json.load(f)

# context index: (candidate, issue|None) -> {"context_bio","context_points",[...]}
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

# collect responses per issue
issue_to_responses = defaultdict(list)
for candidate, issues in (candidate_data or {}).items():
    for issue, response in (issues or {}).items():
        text = (response or "").strip()
        if text:
            issue_to_responses[issue].append((candidate, text))

# ========= helpers =========
def _truncate(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n]

def extract_json_array(text: str) -> list:
    if not text:
        return []
    t = text.strip()
    # direct parse
    if t.startswith("[") and t.endswith("]"):
        try:
            obj = json.loads(t)
            return obj if isinstance(obj, list) else []
        except Exception:
            pass
    # first [...] non-greedy
    m = re.search(r"\[[\s\S]*?\]", t)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, list) else []
        except Exception:
            return []
    return []

# ========= error classes =========
class RateLimited(Exception): pass
class TransientLLMError(Exception): pass

def _classify_exc(e: Exception):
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

# ========= LLM call =========
@retry(wait=wait_exponential(min=1, max=10),
       stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)),
       reraise=True)
def call_llm(prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Return ONLY valid JSON (a list). No markdown, no explanation."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=700,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        _classify_exc(e)

# ========= prompt builders =========
FEW_SHOT = (
    "Example format (do not copy labels verbatim):\n"
    '[{"label":"Regulatory reform and infrastructure investment","summary":"Reduce regulatory delays and invest in transportation and energy infrastructure to accelerate growth."},'
    '{"label":"Targeted tax relief for small businesses","summary":"Lower taxes and provide incentives to support hiring and capital investment among small firms."}]'
)

def build_prompt(issue: str, responses: list[tuple[str, str]], ctx_points: list[str] | None) -> str:
    joined_resp = "\n\n".join([f"{cand}: {text}" for cand, text in responses])
    joined_resp = _truncate(joined_resp, 5000)
    hints = ", ".join(ISSUE_HINTS.get(issue, []))
    ctx_block = ""
    if ctx_points:
        lines = [p.strip() for p in ctx_points if p and p.strip()]
        if lines:
            ctx_block = "CONTEXT (use if relevant):\n" + "\n".join(f"- {p}" for p in lines[:8]) + "\n\n"

    return (
        f"You are analyzing how candidates describe their positions on the issue of '{issue}'.\n"
        "Your goal is to extract a list of the main **policy positions** that exist in this issue space across all responses.\n\n"
        "Instructions:\n"
        "- If the evidence is vague/insufficient, return an empty list: []\n"
        "- Do NOT mention candidate names.\n"
        "- Write each position as a neutral, general stance.\n"
        "- 'label' is 5–10 words; 'summary' is 1–2 neutral sentences.\n"
        f"- Consider these topical hints only if supported by the evidence: {hints}\n\n"
        + ctx_block +
        f"Responses:\n{joined_resp}\n\n"
        "Return ONLY valid JSON list of objects with keys 'label' and 'summary'.\n"
        + FEW_SHOT
    )

def build_strict_prompt(issue: str, responses: list[tuple[str, str]], ctx_points: list[str] | None) -> str:
    """Second attempt: ask for 2–5 positions if any evidence exists."""
    base = build_prompt(issue, responses, ctx_points)
    tail = (
        "\n\nIf you find at least some evidence, return 2–5 distinct positions; "
        "otherwise return []. Do not add any commentary outside JSON."
    )
    return base + tail

# ========= Run extraction per issue =========
all_outputs: dict[str, list] = {}

for issue, responses in issue_to_responses.items():
    # gather context bullets from all candidates present for this issue
    ctx_points_pool = []
    for cand, _ in responses:
        ctx = context_index.get((cand, issue)) or context_index.get((cand, None))
        if ctx:
            pts = ctx.get("context_points") or []
            ctx_points_pool.extend([p for p in pts if p and isinstance(p, str)])
    # dedupe context points while preserving order
    seen = set(); ctx_points = []
    for p in ctx_points_pool:
        if p not in seen:
            seen.add(p); ctx_points.append(p)

    print(f"\n⏳ Extracting positions for issue: {issue}")

    # first attempt
    prompt = build_prompt(issue, responses, ctx_points)
    try:
        raw = call_llm(prompt)
        print(f"🔎 Raw output (first 800 chars) for '{issue}':\n{raw[:800]}\n")
        parsed = extract_json_array(raw)

        # strict retry if empty/invalid
        if not parsed:
            strict_prompt = build_strict_prompt(issue, responses, ctx_points)
            raw2 = call_llm(strict_prompt)
            print(f"🔁 Strict retry raw (first 800 chars) for '{issue}':\n{raw2[:800]}\n")
            parsed = extract_json_array(raw2)

        if not parsed:
            print(f"⚠️  Warning: Empty or invalid JSON for '{issue}' — returning [].")
            all_outputs[issue] = []
            continue

        # normalize
        norm = []
        for item in parsed:
            if isinstance(item, dict):
                label = str(item.get("label", "")).strip()
                summary = str(item.get("summary", "")).strip()
                if label or summary:
                    norm.append({"label": label, "summary": summary})
        all_outputs[issue] = norm

    except Exception as e:
        print(f"❌ Failed on issue '{issue}': {e}")
        all_outputs[issue] = []

# ========= Save =========
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(all_outputs, f, indent=2, ensure_ascii=False)

print(f"\n✅ Saved extracted issue position options to: {OUTPUT_PATH}")
