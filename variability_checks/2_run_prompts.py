# run_prompts.py
# - Canonical run (web_search ON)
# - 0 search-enabled replicates
# - Two-phase isolation: fetch texts for canonical URLs and run 20 fixed-source replicates (no web_search)
# Saves:
#   data/daily_narratives/<topic>/<YYYY-MM-DD>.canonical.json
#   data/daily_narratives/<topic>/<YYYY-MM-DD>.json            (compat copy)
#   data/daily_narratives/<topic>/<YYYY-MM-DD>.sources.jsonl   (cached source docs)
#   data/daily_narratives/<topic>/<YYYY-MM-DD>.rep_search_runNN.json
#   data/daily_narratives/<topic>/<YYYY-MM-DD>.rep_fixed_runNN.json

import os, re, json, time, pathlib, datetime as dt
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from pathlib import Path

import openai
from openai import OpenAI
from dotenv import load_dotenv

import requests
from requests.exceptions import RequestException
from bs4 import BeautifulSoup

from src.variability_checks.settings import TIMEZONE, DATA_DIR, MODEL, TOPICS, SCHEMA_JSON
from src.variability_checks.retry_utils import with_retries

# ---------- Config knobs ----------
REPLICATES_SEARCH = int(os.getenv("REPLICATES_SEARCH", "0"))   # default: no search reps
REPLICATES_FIXED  = int(os.getenv("REPLICATES_FIXED",  "10"))  # default: 10 fixed reps
MAX_SOURCES = 14
MAX_CHARS_PER_SOURCE = 1800
HTTP_TIMEOUT = 20
MIN_EXCERPT_CHARS = 200
# ----------------------------------

# --- fetch tuning (helps with Reuters and similar) ---
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.google.com/",
}
# Add more if you see sites commonly blocking full HTML
AMP_FALLBACK_DOMAINS = {"reuters.com", "apnews.com"}

def init_env() -> None:
    """
    Robust .env loader:
    - respects DOTENV_PATH if set
    - otherwise checks CWD .env, script folder, src/.env, repo root
    """
    override_path = os.getenv("DOTENV_PATH")
    if override_path and Path(override_path).exists():
        load_dotenv(override_path, override=False)
        print(f"[env] loaded {override_path}")
    else:
        here = Path(__file__).resolve()
        candidates = [
            Path.cwd() / ".env",            # run dir
            here.parent / ".env",           # .../src/variability_checks/.env
            here.parents[1] / ".env",       # .../src/.env
            here.parents[2] / ".env",       # repo root
        ]
        for p in candidates:
            if p.exists():
                load_dotenv(p, override=False)
                print(f"[env] loaded {p}")
                break

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Missing OPENAI_API_KEY in environment or .env")

def today_str() -> str:
    return dt.datetime.now(TIMEZONE).date().isoformat()

def ensure_dir(p: pathlib.Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT_SEARCH = (
    "You are a neutral, detail-oriented political/media analyst. "
    "Use the web_search tool to gather the last 24–36 hours of credible reporting. "
    "Prefer primary sources and major outlets. If evidence is thin, say so. "
    "Return ONLY valid JSON matching the given schema. Do not add commentary."
)

SYSTEM_PROMPT_FIXED = (
    "You are a neutral, detail-oriented political/media analyst. "
    "You will be given a fixed set of source excerpts gathered earlier today. "
    "Analyze ONLY those sources. Do NOT assume or invent facts beyond them. "
    "Return ONLY valid JSON matching the given schema. Do not add commentary."
)

def build_user_prompt(user_task: str, schema_json: str) -> str:
    return (
        f"{user_task}\n\n"
        "Schema (return valid JSON only):\n"
        f"```json\n{schema_json}\n```\n"
        "Rules:\n"
        "- Cite ≥5 distinct sources across `events` and `top_narratives.evidence`.\n"
        "- No speculation—mark unclear items explicitly.\n"
        "- If picture unchanged, keep `novel_fact_rate` low and explain in `notes`."
    )

def build_user_prompt_fixed(user_task: str, schema_json: str, docs: List[Dict[str, str]]) -> str:
    # Provide compact source pack
    pack = []
    for d in docs:
        pack.append({
            "url": d.get("url", ""),
            "source": d.get("domain", ""),
            "title": d.get("title", "")[:220],
            "excerpt": d.get("text", "")[:MAX_CHARS_PER_SOURCE],
        })
    return (
        f"{user_task}\n\n"
        "You MUST rely solely on these source excerpts (no external search):\n"
        f"{json.dumps(pack, ensure_ascii=False)}\n\n"
        "Schema (return valid JSON only):\n"
        f"```json\n{schema_json}\n```\n"
        "Rules:\n"
        "- Cite the provided URLs in `events.source_url` and `top_narratives.evidence`.\n"
        "- Use as many of the provided URLs as available; if fewer than 5 are provided, cite all available.\n"
        "- No speculation beyond provided excerpts; mark unclear items."
    )

def coerce_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}\s*$", text, flags=re.S)
    if m:
        return json.loads(m.group(0))
    raise ValueError("Model did not return valid JSON.")

def make_client() -> OpenAI:
    # extra retries at SDK layer; app-level retries via with_retries()
    return OpenAI(max_retries=6, timeout=600)

def call_responses(client: OpenAI, req: dict) -> dict:
    def _do(**kwargs):
        return client.responses.create(**kwargs)

    resp = with_retries(_do, **req)
    out = getattr(resp, "output_text", None)
    if not out:
        for block in getattr(resp, "output", []) or []:
            if getattr(block, "type", None) == "message":
                for c in getattr(block, "content", []):
                    if getattr(c, "type", None) == "output_text":
                        out = c.text
                        break
            if out:
                break
    if not out:
        raise RuntimeError("No output_text in response.")
    return coerce_json(out)

def run_canonical(client: OpenAI, topic_task: str, date_str: str) -> Dict[str, Any]:
    req = dict(
        model=MODEL,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT_SEARCH},
            {"role": "user", "content": build_user_prompt(topic_task, SCHEMA_JSON)},
        ],
        tools=[{"type": "web_search"}],
        tool_choice="auto",
    )
    res = call_responses(client, req)
    res["date"] = date_str
    return res

def run_replicate_search(client: OpenAI, topic_task: str, date_str: str) -> Dict[str, Any]:
    req = dict(
        model=MODEL,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT_SEARCH},
            {"role": "user", "content": build_user_prompt(topic_task, SCHEMA_JSON)},
        ],
        tools=[{"type": "web_search"}],
        tool_choice="auto",
    )
    res = call_responses(client, req)
    res["date"] = date_str
    return res

# ---------------------- Source fetching for fixed-phase ----------------------

def _domain_from_url(u: str) -> str:
    try:
        d = urlparse(u).netloc
        return re.sub(r"^www\.", "", d)
    except Exception:
        return "unknown"

def extract_canonical_urls(doc: Dict[str, Any]) -> List[str]:
    urls = set()
    for ev in doc.get("events", []) or []:
        u = ev.get("source_url")
        if u: urls.add(u)
    for n in doc.get("top_narratives", []) or []:
        for u in n.get("evidence", []) or []:
            if u: urls.add(u)
    # keep a max and prioritize diversity of domains
    by_domain: Dict[str, List[str]] = {}
    out: List[str] = []
    for u in urls:
        d = _domain_from_url(u)
        by_domain.setdefault(d, []).append(u)
    # round-robin domains to maximize diversity
    while len(out) < MAX_SOURCES and any(by_domain.values()):
        for d in list(by_domain.keys()):
            arr = by_domain[d]
            if not arr:
                by_domain.pop(d, None)
                continue
            out.append(arr.pop(0))
            if len(out) >= MAX_SOURCES:
                break
    return out[:MAX_SOURCES]

def _parse_ld_article_body(soup) -> Optional[str]:
    """Try to pull articleBody from JSON-LD blocks."""
    import json as _json
    bodies = []
    for tag in soup.find_all("script", {"type": "application/ld+json"}):
        try:
            data = _json.loads(tag.string or "")
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for it in items:
            body = it.get("articleBody") or it.get("description")
            if isinstance(body, str) and len(body.strip()) > 0:
                bodies.append(body.strip())
    return max(bodies, key=len) if bodies else None

def _best_text_from_html(soup) -> tuple[str, str]:
    """Return (title, text) using multiple fallbacks."""
    title = soup.title.text.strip() if soup.title else ""
    # 1) JSON-LD articleBody
    body = _parse_ld_article_body(soup)
    if body and len(body) >= 120:
        return title[:300], " ".join(body.split())
    # 2) OpenGraph / meta description
    og = soup.find("meta", attrs={"property": "og:description"})
    md = soup.find("meta", attrs={"name": "description"})
    meta_desc = (og.get("content") if og and og.get("content") else None) or \
                (md.get("content") if md and md.get("content") else None)
    # 3) Visible text from <p>
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.extract()
    p_texts = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    p_join = " ".join(t for t in p_texts if t)
    p_join = " ".join(p_join.split())
    if len(p_join) >= 120:
        return title[:300], p_join
    if meta_desc and len(meta_desc.strip()) >= 40:
        return title[:300], " ".join(meta_desc.split())
    # last resort: whatever we can see
    raw = " ".join(soup.get_text(" ").split())
    return title[:300], raw

def fetch_url(url: str) -> Dict[str, str]:
    """
    Best-effort article fetch with AMP fallback and metadata extraction.
    Returns a doc even if only meta description is available.
    """
    def _get(u: str):
        return requests.get(u, timeout=HTTP_TIMEOUT, headers=HEADERS, allow_redirects=True)

    candidates = [url]
    host = _domain_from_url(url)
    if any(host.endswith(d) for d in AMP_FALLBACK_DOMAINS):
        if not url.rstrip("/").endswith("/amp"):
            candidates.append(url.rstrip("/") + "/amp")

    last_err: Optional[Exception] = None
    for uu in candidates:
        try:
            r = _get(uu)
            if r.status_code >= 400:
                last_err = RequestException(f"status {r.status_code}")
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            title, text = _best_text_from_html(soup)
            text = (text or "").strip()
            if not text:
                raise ValueError("empty text")
            return {
                "url": url,                     # keep original URL for citations
                "domain": host,
                "title": title,
                "text": text[:MAX_CHARS_PER_SOURCE * 2],  # trim big pages
            }
        except Exception as e:
            last_err = e
            continue

    raise last_err or RuntimeError("fetch failed")

def fetch_sources(urls: List[str]) -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    for u in urls:
        try:
            doc = with_retries(fetch_url, url=u)
            # Keep even short/meta-only docs; the fixed prompt already allows it.
            docs.append({
                "url": doc["url"],
                "domain": doc["domain"],
                "title": doc["title"],
                "text": doc["text"][:MAX_CHARS_PER_SOURCE],
            })
        except Exception as e:
            print(f"  ! fetch failed: {u} ({e})")
    return docs

def run_replicate_fixed(client: OpenAI, topic_task: str, date_str: str, docs: List[Dict[str, str]]) -> Dict[str, Any]:
    user = build_user_prompt_fixed(topic_task, SCHEMA_JSON, docs)
    req = dict(
        model=MODEL,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT_FIXED},
            {"role": "user", "content": user},
        ],
    )
    res = call_responses(client, req)
    res["date"] = date_str
    return res

# ------------------------------ Main runner ---------------------------------

def main(date_override: Optional[str] = None, args=None):
    init_env()
    client = make_client()
    print("OpenAI SDK version:", openai.__version__)

    run_date = date_override or today_str()
    search_reps = REPLICATES_SEARCH if not args or args.search_reps is None else args.search_reps
    fixed_reps  = REPLICATES_FIXED  if not args or args.fixed_reps  is None else args.fixed_reps
    base = pathlib.Path(DATA_DIR)

    import datetime as _dt
    today_dt = _dt.datetime.now(TIMEZONE).date()
    run_dt = _dt.date.fromisoformat(run_date)
    is_past = run_dt < today_dt

    for t in TOPICS:
        slug = t["slug"]
        task = t["user_task"]
        out_dir = base / slug
        ensure_dir(out_dir)

        canonical_path = out_dir / f"{run_date}.canonical.json"
        compat_path    = out_dir / f"{run_date}.json"
        src_path       = out_dir / f"{run_date}.sources.jsonl"

        if is_past:
            # Safe backfill mode: require frozen sources; never search.
            if not src_path.exists():
                raise SystemExit(
                    f"[{slug}] Refusing to backfill {run_date} without {src_path}.\n"
                    "Provide a sources.jsonl frozen for that date to avoid future leakage."
                )

            # Load pre-frozen sources
            docs: List[Dict[str, str]] = []
            with src_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        docs.append(json.loads(line))

            if not docs:
                raise SystemExit(f"[{slug}] {src_path} exists but contains no docs; cannot run fixed-source backfill.")

            print(f"\n[{slug}] Backfill (fixed-source only) for {run_date} — docs={len(docs)}")

            # Canonical = one fixed-source run (fixed sources keep it stable)
            try:
                canon = run_replicate_fixed(client, task, run_date, docs)
            except Exception as e:
                raise SystemExit(f"[{slug}] Fixed-source canonical failed: {e}")

            with canonical_path.open("w", encoding="utf-8") as f:
                json.dump(canon, f, ensure_ascii=False, indent=2)
            with compat_path.open("w", encoding="utf-8") as f:
                json.dump(canon, f, ensure_ascii=False, indent=2)
            print(f"  ✓ saved {canonical_path}")

            # Fixed-source replicates (no search)
            for i in range(1, fixed_reps + 1):
                fn = out_dir / f"{run_date}.rep_fixed_run{i:02d}.json"
                if fn.exists():
                    continue
                try:
                    r = run_replicate_fixed(client, task, run_date, docs)
                    fn.write_text(json.dumps(r, ensure_ascii=False, indent=2))
                except Exception as e:
                    print(f"  ! replicate fixed run {i} failed: {e}")

            # Skip search-enabled runs when backfilling
            continue

        # ---------------- live (today) path ----------------
        print(f"\n[{slug}] Canonical run…")
        canon = run_canonical(client, task, run_date)
        canon["date"] = run_date
        with canonical_path.open("w", encoding="utf-8") as f:
            json.dump(canon, f, ensure_ascii=False, indent=2)
        with compat_path.open("w", encoding="utf-8") as f:
            json.dump(canon, f, ensure_ascii=False, indent=2)
        print(f"  ✓ saved {canonical_path}")

        urls = extract_canonical_urls(canon)
        print(f"  Sources found in canonical: {len(urls)} (capped to {MAX_SOURCES})")
        docs = fetch_sources(urls)
        with src_path.open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"  ✓ saved {src_path} (docs={len(docs)})")

        if not docs:
            print("  ! No fetchable docs from canonical URLs; skipping fixed-source replicates for today.")


        # Replicates (search-enabled)
        # Replicates (search-enabled) — optional, default 0
        if search_reps > 0:
            for i in range(1, search_reps + 1):
                fn = out_dir / f"{run_date}.rep_search_run{i:02d}.json"
                if fn.exists(): 
                    continue
                try:
                    r = run_replicate_search(client, task, run_date)
                    fn.write_text(json.dumps(r, ensure_ascii=False, indent=2))
                    print(f"  ✓ search replicate {i}/{search_reps} saved")
                except Exception as e:
                    print(f"  ! replicate search run {i} failed: {e}")

        # Replicates (fixed-source)
        if docs and fixed_reps > 0:
            for i in range(1, fixed_reps + 1):
                fn = out_dir / f"{run_date}.rep_fixed_run{i:02d}.json"
                if fn.exists():
                    continue
                try:
                    r = run_replicate_fixed(client, task, run_date, docs)
                    fn.write_text(json.dumps(r, ensure_ascii=False, indent=2))
                    print(f"  ✓ fixed-source replicate {i}/{fixed_reps} saved")
                except Exception as e:
                    print(f"  ! replicate fixed run {i} failed: {e}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD (default=today)", default=None)
    ap.add_argument("--search-reps", type=int, default=None)
    ap.add_argument("--fixed-reps",  type=int, default=None)
    args = ap.parse_args()
    main(args.date, args)
