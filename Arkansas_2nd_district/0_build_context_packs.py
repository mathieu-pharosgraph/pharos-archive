#!/usr/bin/env python3
import os, json, re, time, sys
from pathlib import Path
from typing import List, Dict, Any
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import yaml
from dotenv import load_dotenv, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek is OpenAI-compatible
import tempfile, shutil



# ---------- config ----------
SECRETS = os.getenv("SECRETS_PATH", "src/secret.env")
_ = load_dotenv(SECRETS) or load_dotenv(find_dotenv(usecwd=True))

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"

CANDIDATES_YAML = Path("src/Arkansas_2nd_district/context_sources.yaml")
OUTPUT_JSONL   = Path("src/Arkansas_2nd_district/context_ark_2nd.jsonl")

MAX_CHILDREN = 20
CHILD_PATTERNS = ("/issues", "/issue", "/newsroom", "/media", "/press", "/news")
KEEP_HOST_ONLY = True  # don’t wander to other domains

ISSUES = [
    "Inflation and Cost of Living",
    "Economic Development and Jobs",
    "National Debt and Fiscal Responsibility",
    "Healthcare Access and Costs",
    "Immigration and Border Security",
    "Energy Policy and Production",
    "Crime and Public Safety",
    "Education Policy",
    "Agriculture and Rural Development",
    "Infrastructure",
    "Abortion and Reproductive Rights",
    "Gun Rights and Gun Control",
    "Veterans' Affairs",
    "Social Security and Medicare Solvency",
    "Foreign Policy and International Conflict",
    "Taxes",
    "Election Integrity and Voting Rights",
    "Technology and Artificial Intelligence (AI) Regulation",
    "Water and Environmental Conservation",
    "Political Polarization and Bipartisanship",
]

# Incumbents you want to treat more aggressively for per-issue extraction
INCUMBENTS = {
    "French Hill",
}

# Curated keyword hints per issue (used to steer per-issue bullet extraction)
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

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Research; +https://example.org/ctx) Python/requests"
}

# ---------- helpers ----------

def write_atomic_jsonl(lines_iterable, final_path: Path):
    final_path.parent.mkdir(parents=True, exist_ok=True)
    # Use a local, non-synced tmp file (system temp)
    fd, tmp_path = tempfile.mkstemp(prefix="ctx_", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmpf:
            for line in lines_iterable:
                tmpf.write(line)
        # Atomic replace into the Google Drive path
        os.replace(tmp_path, str(final_path))
    except Exception:
        # Clean up tmp on any error
        try: os.remove(tmp_path)
        except Exception: pass
        raise

def _domain(u: str) -> str:
    try:
        return urlparse(u).netloc
    except Exception:
        return ""

def is_placeholder(url: str) -> bool:
    return "<page>" in url or "<campaign-site>" in url

def fetch_text(url: str, timeout=20) -> str:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script","style","noscript","header","footer","nav","svg","form"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return re.sub(r"\s{2,}", " ", text)[:50000]
    except Exception:
        return ""

def crawl_children(start_url: str, limit=MAX_CHILDREN) -> list[str]:
    """Depth-1 crawl limited to same host + child patterns; returns list of URLs (including start_url)."""
    try:
        r = requests.get(start_url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
    except Exception:
        return [start_url]
    host = urlparse(start_url).netloc
    out = [start_url]
    seen = {start_url}
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("#") or href.startswith("mailto:"): 
            continue
        try:
            full = requests.compat.urljoin(start_url, href)
            if KEEP_HOST_ONLY and urlparse(full).netloc != host:
                continue
            if not any(p in urlparse(full).path for p in CHILD_PATTERNS):
                continue
            if full not in seen:
                out.append(full); seen.add(full)
                if len(out) >= limit: break
        except Exception:
            pass
    return out

def fetch_bundle(urls: list[str]) -> list[str]:
    """Fetch pages; for facebook.com also try m.facebook.com once."""
    texts = []
    for u in urls:
        if is_placeholder(u):
            continue
        texts.append(fetch_text(u))
        if "facebook.com" in u and "m.facebook.com" not in u:
            murl = u.replace("www.facebook.com", "m.facebook.com")
            texts.append(fetch_text(murl))
    return [t for t in texts if t.strip()]

def dedupe_snippets(snips: list[str], min_len=180, keep=12) -> list[str]:
    seen = set(); out=[]
    for s in snips:
        s = (s or "").strip()
        if len(s) < min_len: 
            continue
        k = s[:1200]
        if k not in seen:
            seen.add(k)
            out.append(s[:5000])
        if len(out) >= keep:
            break
    return out

def collect_snippets_for_candidate(urls: list[str]) -> list[str]:
    """Fetch seed pages and depth-1 children for same host if applicable."""
    blobs = []
    for u in urls:
        if is_placeholder(u): 
            continue
        # crawl only the congressional site / official site
        if urlparse(u).netloc.endswith("house.gov"):
            children = crawl_children(u, limit=MAX_CHILDREN)
            blobs.extend(fetch_bundle(children))
        else:
            blobs.extend(fetch_bundle([u]))
    return dedupe_snippets(blobs, min_len=180, keep=12)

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

@retry(wait=wait_exponential(min=1,max=10), stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def llm_summarize_bio_points(candidate: str, snippets: List[str]) -> Dict[str, Any]:
    joined = "\n\n".join(f"[{i+1}] {s}" for i,s in enumerate(snippets, start=1))
    prompt = (
        "Summarize the candidate strictly from the SNIPPETS.\n"
        "Return JSON with keys: bio (<=80 words), points (3-6 concise bullets), caveats (<=2 bullets if uncertainty).\n"
        "Avoid advocacy and do not invent facts.\n\n"
        f"Candidate: {candidate}\nSNIPPETS:\n{joined}\n"
    )
    try:
        r = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role":"system","content":"Neutral elections analyst. Return JSON only."},
                {"role":"user","content":prompt},
            ],
            temperature=0.2, max_tokens=600
        )
        text = (r.choices[0].message.content or "").strip()
        # naive JSON pull
        i, j = text.find("{"), text.rfind("}")
        return json.loads(text[i:j+1]) if i != -1 and j != -1 else {"bio":"","points":[],"caveats":[]}
    except Exception as e:
        _classify_exc(e)
        return {"bio":"","points":[],"caveats":[]}

@retry(wait=wait_exponential(min=1,max=10), stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)), reraise=True)
def llm_issue_bullets(candidate: str, issue: str, base: dict, snippets: list[str]) -> list[str]:
    # Build a compact evidence block from snippets (already deduped upstream)
    joined = "\n\n".join(f"[{i+1}] {s}" for i, s in enumerate(snippets[:10], start=1))
    hints = ", ".join(ISSUE_HINTS.get(issue, []))
    prompt = (
        "Using only the SNIPPETS (and the brief bio/points), extract up to 4 bullets for this ISSUE "
        "that reflect the candidate's stance or public portrayal. If unclear, return []. "
        "Avoid the candidate's name; write generic, policy-relevant bullets suitable for downstream scoring.\n\n"
        f"Candidate: {candidate}\n"
        f"ISSUE: {issue}\n"
        f"HINTS (optional, do not fabricate if not supported): {hints}\n"
        f"BIO: {base.get('bio','')}\n"
        f"BASE_POINTS: {base.get('points',[])}\n"
        f"SNIPPETS:\n{joined}\n\n"
        "Return JSON array of strings."
    )
    try:
        r = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "Neutral, descriptive analyst. JSON array only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,  # keep it cautious/grounded
            max_tokens=450
        )
        text = (r.choices[0].message.content or "").strip()
        if text.startswith("[") and text.endswith("]"):
            return json.loads(text)
        m = re.search(r"\[[\s\S]*?\]", text)
        return json.loads(m.group(0)) if m else []
    except Exception as e:
        _classify_exc(e)
        return []


def main():
    if not CANDIDATES_YAML.exists():
        print(f"Missing {CANDIDATES_YAML}. Create it first (see example below).")
        sys.exit(1)

    with open(CANDIDATES_YAML) as f:
        cfg = yaml.safe_load(f)

    lines = []  # collect all JSONL lines in memory (small)
    for cand, info in cfg.get("candidates", {}).items():
        urls = info.get("urls", [])
        snippets = collect_snippets_for_candidate(urls)

        base = llm_summarize_bio_points(cand, snippets)
        lines.append(json.dumps({
            "candidate": cand,
            "issue": None,
            "context_bio": base.get("bio",""),
            "context_points": base.get("points",[]),
            "caveats": base.get("caveats",[]),
            "sources": urls,
        }) + "\n")

        for issue in ISSUES:
            if (cand in INCUMBENTS) or snippets:
                bullets = llm_issue_bullets(cand, issue, base, snippets)
                if bullets:
                    lines.append(json.dumps({
                        "candidate": cand,
                        "issue": issue,
                        "context_bio": base.get("bio",""),
                        "context_points": bullets,
                        "sources": urls,
                    }) + "\n")
        time.sleep(0.2)

    # Single atomic write at the end
    write_atomic_jsonl(lines, OUTPUT_JSONL)
    print(f"✓ Wrote context packs → {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
