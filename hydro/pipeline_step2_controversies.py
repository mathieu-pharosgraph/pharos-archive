#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 — Find & summarize controversies per product (links + LLM synthesis)
Adds local caching to skip already-processed searches and page fetches.

Writes:
  outputs/controversies/controversies_<ts>.json

Cache:
  outputs/controversies_cache/search/<product_slug>.json  (DuckDuckGo results)
  outputs/controversies_cache/pages/<sha1(url)>.json      (extracted page text)
"""

from __future__ import annotations
import os, json, time, httpx, tldextract, hashlib
from typing import List, Dict, Any
from pathlib import Path
from datetime import datetime, timezone, timedelta
import re
from collections import OrderedDict
import argparse
import sys

from dotenv import load_dotenv
# --- Support both package names (new: ddgs; old: duckduckgo_search) ---
try:
    from ddgs import DDGS  # pip install ddgs
except Exception:  # pragma: no cover
    from duckduckgo_search import DDGS  # pip install duckduckgo-search

import trafilatura
from openai import OpenAI, APIConnectionError, RateLimitError, APIError

# -------------------- CONFIG --------------------
OUTPUT_DIR = Path("outputs")
CONTRO_DIR = OUTPUT_DIR / "controversies"; CONTRO_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = OUTPUT_DIR / "controversies_cache"
SEARCH_CACHE_DIR = CACHE_DIR / "search"; SEARCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PAGES_CACHE_DIR  = CACHE_DIR / "pages";  PAGES_CACHE_DIR.mkdir(parents=True, exist_ok=True)

MAX_LINKS = int(os.getenv("CONTRO_MAX_LINKS", "20"))         # per product
FETCH_TIMEOUT = float(os.getenv("CONTRO_FETCH_TIMEOUT", "15.0"))
SEARCH_TTL_DAYS = int(os.getenv("CONTRO_SEARCH_TTL_DAYS", "7"))
PAGE_TTL_DAYS   = int(os.getenv("CONTRO_PAGE_TTL_DAYS", "30"))
RESPECT_CACHE   = os.getenv("CONTRO_RESPECT_CACHE", "true").lower() != "false"

MODEL = os.getenv("SHUNT_MODEL", "gpt-4o")
load_dotenv("src/secret.env")

KEYWORDS = [
    "controversy","recall","lawsuit","complication","malfunction","revision",
    "infection","failure rate","safety alert","FDA","MHRA","warning","adverse event"
]

REGULATORY_DOMAINS = [
    "fda.gov", "accessdata.fda.gov", "open.fda.gov",
    "mhra.gov.uk", "gov.uk",
    "ema.europa.eu",
]
MEDICAL_DOMAINS = [
    "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
    "nejm.org", "thelancet.com", "jamanetwork.com",
]
TRUST_PRIORITY = REGULATORY_DOMAINS + MEDICAL_DOMAINS

EXCEL_PATHS = [
    "products - pediatric_hydro-encephalitis.xlsx",
    "./products - pediatric_hydro-encephalitis.xlsx",
] 

LANG = os.getenv("CONTRO_LANG", "en").lower()
BLOCK_TLDS = (".cn", ".ru")  # extend as needed
BLOCK_HOST_SUBSTR = ("weixin", "baidu", "sina", "sohu", "qq.com")

# ------------------------------------------------

def probably_english(*texts: str) -> bool:
    joined = " ".join([t for t in texts if t])
    if not joined.strip():
        return True
    letters = sum(ch.isalpha() for ch in joined)
    latin = sum(ch.isascii() and ch.isalpha() for ch in joined)
    return (latin / max(1, letters)) >= 0.6

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_CSE_ID  = os.getenv("GOOGLE_CSE_ID", "")
SEARCH_BACKEND = os.getenv("CONTRO_SEARCH_BACKEND", "auto").lower()  # auto|google|ddg

GOOGLE_PAGE_SIZE = 10  # API max per page

def google_cse_search_single(query: str, max_results: int = 10) -> list[dict]:
    """One Google CSE call (handles pagination). Returns [{title,url,snippet,host}, ...]."""
    if not (GOOGLE_API_KEY and GOOGLE_CSE_ID):
        return []
    out = []
    start = 1
    while len(out) < max_results:
        num = min(GOOGLE_PAGE_SIZE, max_results - len(out))
        params = {
            "key": GOOGLE_API_KEY,
            "cx": GOOGLE_CSE_ID,
            "q": query,
            "num": num,
            "start": start,
            "lr": "lang_en",
            "safe": "active",
            "dateRestrict": "y10",
        }
        r = httpx.get("https://www.googleapis.com/customsearch/v1", params=params, timeout=FETCH_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        items = data.get("items", [])
        for it in items:
            url = it.get("link") or ""
            title = (it.get("title") or "").strip()
            snippet = (it.get("snippet") or "").strip()
            if not url or not title:
                continue
            host = host_from_url(url)
            # keep trusted domains; filter obvious non-English/blocked hosts otherwise
            if not any(host.endswith(d) for d in TRUST_PRIORITY):
                if host.endswith(BLOCK_TLDS) or any(b in host for b in BLOCK_HOST_SUBSTR):
                    continue
                if not probably_english(title, snippet):
                    continue
            out.append({"title": title[:200], "url": url, "snippet": snippet[:300], "host": host, "trust": score_domain(host)})
        if "nextPage" not in data.get("queries", {}):
            break
        start += GOOGLE_PAGE_SIZE
        time.sleep(0.05)
    return out

def google_search_multi(product: str, meta: dict, max_results: int = MAX_LINKS) -> list[dict]:
    """Run multiple targeted queries via Google CSE, merge, dedupe, rank by trust."""
    cache_path = SEARCH_CACHE_DIR / f"{slugify(product)}.json"
    if RESPECT_CACHE and is_fresh(cache_path, SEARCH_TTL_DAYS):
        return (json.load(open(cache_path, "r", encoding="utf-8")) or [])[:max_results]

    queries = generate_queries(product, meta)
    seen = set(); items: list[dict] = []
    for q in queries:
        try:
            results = google_cse_search_single(q, max_results=10)
        except Exception as e:
            # If CSE quota/exceptions hit, stop early; we'll fall back to DDG upstream
            results = []
        for r in results:
            key = (r["host"], r["title"].lower())
            if key in seen: 
                continue
            seen.add(key)
            items.append(r)
        time.sleep(0.05)

    items = sorted(items, key=lambda x: (-x["trust"], x["host"], x["title"]))[:max_results]
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    return items

def search_multi(product: str, meta: dict, max_results: int = MAX_LINKS) -> list[dict]:
    """Backend chooser: Google first (if configured) then DDG fallback, or vice-versa."""
    if SEARCH_BACKEND in ("google", "auto") and GOOGLE_API_KEY and GOOGLE_CSE_ID:
        try:
            items = google_search_multi(product, meta, max_results)
            if items: 
                print("Search backend: Google CSE", flush=True)
                return items
        except Exception as e:
            if SEARCH_BACKEND == "google":
                raise
            print(f"Google failed ({e}); falling back to DDG.", flush=True)
    print("Search backend: DDG", flush=True)
    return ddg_search_multi(product, meta, max_results)


def log(msg: str, *, v: bool = True):
    # v=False means only print when --verbose was passed
    if v:
        print(msg, flush=True)

def parse_args():
    p = argparse.ArgumentParser(description="Fetch & summarize controversies.")
    p.add_argument("--product", help="Only run for a single product (exact match).")
    p.add_argument("--nocache", action="store_true", help="Ignore caches for search and pages.")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args()

def latest_step1_json() -> Path:
    cand = sorted(OUTPUT_DIR.glob("shunt_llm_analysis_*.json"))
    if not cand:
        raise FileNotFoundError("Run Step 1 first (no shunt_llm_analysis_*.json).")
    return cand[-1]


def read_products(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return sorted({r["product"] for r in data if isinstance(r, dict) and r.get("product")})


def slugify(name: str) -> str:
    s = "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-")
    return "-".join(part for part in s.split("-") if part)


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def is_fresh(path: Path, ttl_days: int) -> bool:
    if not path.exists():
        return False
    age = datetime.now(timezone.utc) - datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return age <= timedelta(days=ttl_days)


def _host_from_url(url: str) -> str:
    if not url:
        return ""
    ext = tldextract.extract(url)  # ExtractResult(subdomain, domain, suffix)
    parts = [ext.subdomain, ext.domain, ext.suffix]
    return ".".join([p for p in parts if p])


def ddg_search_multi(product: str, meta: Dict[str, Dict[str, str]], max_results: int = MAX_LINKS) -> List[Dict[str, Any]]:
    """
    Run several targeted queries, merge, dedupe, and rank by trust domain first.
    Cached by product.
    """
    cache_path = SEARCH_CACHE_DIR / f"{slugify(product)}.json"
    if RESPECT_CACHE and is_fresh(cache_path, SEARCH_TTL_DAYS):
        with open(cache_path, "r", encoding="utf-8") as f:
            return (json.load(f) or [])[:max_results]

    queries = generate_queries(product, meta)
    seen = set()
    items: List[Dict[str, Any]] = []
    with DDGS() as ddgs:
        for q in queries:
            try:
                for r in ddgs.text(q, max_results=10, safesearch="Moderate", region="us-en", timelimit="y10"):
                    url = r.get("href") or r.get("url") or ""
                    title = (r.get("title") or "").strip()
                    if not url or not title:
                        continue
                    host = host_from_url(url)
                    if not any(host.endswith(d) for d in TRUST_PRIORITY):
                        if host.endswith(BLOCK_TLDS) or any(b in host for b in BLOCK_HOST_SUBSTR):
                            continue
                        if not probably_english(title, r.get("body")):
                            continue
                    key = (host, title.lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append({
                        "title": title[:200],
                        "url": url,
                        "snippet": (r.get("body") or "")[:300],
                        "host": host,
                        "trust": score_domain(host),
                    })
            except Exception:
                continue
            time.sleep(0.05)

    # rank: trusted domains first, then keep original order
    items = sorted(items, key=lambda x: (-x["trust"], x["host"], x["title"]))
    items = items[:max_results]

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    return items



def fetch_text(url: str) -> str:
    """
    Cached page fetch + text extraction.
    """
    if not url:
        return ""
    key = sha1(url)
    cache_path = PAGES_CACHE_DIR / f"{key}.json"
    if RESPECT_CACHE and is_fresh(cache_path, PAGE_TTL_DAYS):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return (json.load(f) or {}).get("text", "")
        except Exception:
            pass

    try:
        with httpx.Client(timeout=FETCH_TIMEOUT, headers={"User-Agent": "Mozilla/5.0"}) as client:
            r = client.get(url, follow_redirects=True)
            r.raise_for_status()
            txt = trafilatura.extract(r.text, favor_precision=True) or ""
            txt = txt.strip()
    except Exception:
        txt = ""

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"url": url, "text": txt, "fetched_at": datetime.now(timezone.utc).isoformat()}, f)

    return txt


def summarize_with_gpt(client: OpenAI, product: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    # Prepare compact sources
    sources = []
    for it in items:
        body = fetch_text(it.get("url", ""))[:1500]
        host = _host_from_url(it.get("url", ""))
        sources.append({
            "title": (it.get("title", "") or "")[:180],
            "url": it.get("url", "") or "",
            "host": host,
            "snippet": (it.get("snippet", "") or "")[:300],
            "extract": body
        })
        time.sleep(0.05)

    sys = (
        "You are a careful medical-news analyst. Use ONLY the provided extracts. "
        "Focus on genuine controversies: recalls, regulatory warnings, adverse event patterns, device malfunctions, lawsuits, "
        "or serious, repeated complications. Minor usability notes or marketing claims are NOT controversies. "
        "If an item is supported by only one low-credibility source, mark it as low confidence and lower its severity. "
        "Output strict JSON."
    )

    prompt = {
        "role": "user",
        "content": (
            f"Product: {product}\n\n"
            "Below are web sources (title, host, snippet, extract). Identify the main controversies/safety topics for this product, "
            "with short labels and 1–2 sentence summaries. Distinguish between established (multiple credible sources or official notices) "
            "and single-source claims (mark as low confidence). Return JSON with:\n"
            "- product\n"
            "- sources: list of {title, url, host}\n"
            "- controversies: list of {label, summary, severity_0_100, confidence: 'established'|'tentative', "
            "  issues:[...], dates_or_period:str, moral_impact:{care,harm,fairness,cheating,loyalty,betrayal,authority,subversion,sanctity,degradation}}\n"
            "All moral_impact scores are 0–10, higher = more favorable for the product on that aspect.\n\n"
            f"SOURCES:\n{json.dumps(sources)[:130000]}"
        ),
    }

    r = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": sys}, prompt],
    )
    return json.loads(r.choices[0].message.content)

def load_product_meta() -> Dict[str, Dict[str, str]]:
    for p in EXCEL_PATHS:
        fp = Path(p)
        if fp.exists():
            try:
                import pandas as pd
                df = pd.read_excel(fp)
                df.columns = [c.strip() if isinstance(c,str) else c for c in df.columns]
                name_col = "Product Name" if "Product Name" in df.columns else ("Product" if "Product" in df.columns else None)
                if not name_col: return {}
                m = {}
                for _, row in df.iterrows():
                    name = str(row.get(name_col,"")).strip()
                    manuf = str(row.get("Manufacturer","")).strip()
                    if name:
                        m[name] = {"manufacturer": manuf}
                return m
            except Exception:
                return {}
    return {}

def sanitize_name(s: str) -> str:
    s = re.sub(r"[®™©]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def host_from_url(url: str) -> str:
    if not url: return ""
    ext = tldextract.extract(url)
    parts = [ext.subdomain, ext.domain, ext.suffix]
    return ".".join([p for p in parts if p])

def score_domain(host: str) -> int:
    # higher score = more trusted
    for i, d in enumerate(TRUST_PRIORITY[::-1], start=1):
        if host.endswith(d):
            return 100 + i  # ensure > any generic host
    return 10  # base

def generate_queries(product: str, meta: Dict[str, Dict[str, str]]) -> List[str]:
    base = sanitize_name(product)
    manuf = (meta.get(product) or {}).get("manufacturer", "")
    tokens = [base]
    if manuf:
        tokens.append(f"{manuf} {base}")
    # add generic forms (valve/shunt)
    if not re.search(r"\b(valve|shunt)\b", base, flags=re.I):
        tokens += [f"{base} valve", f"{base} shunt"]
        if manuf:
            tokens += [f"{manuf} {base} valve", f"{manuf} {base} shunt"]

    kw_sets = [
        "controversy OR recall OR lawsuit OR class action",
        "complication OR malfunction OR failure OR infection OR revision",
        "adverse event OR MAUDE OR safety alert",
        # regulatory/medical focused
        f"(site:{' OR site:'.join(REGULATORY_DOMAINS)})",
        f"(site:{' OR site:'.join(MEDICAL_DOMAINS)})",
    ]

    queries = []
    for t in OrderedDict.fromkeys(tokens):
        for kws in kw_sets:
            queries.append(f'"{t}" (shunt OR hydrocephalus) {kws}')
    return queries


def main():
    args = parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY missing. Add it to secret.env.", flush=True)
        return 2

    # allow CLI to override cache behavior
    global RESPECT_CACHE
    if args.nocache:
        RESPECT_CACHE = False

    client = OpenAI()

    in_path = latest_step1_json()
    log(f"Step-1 JSON: {in_path}")
    products = read_products(in_path)

    # single product quick run
    if args.product:
        products = [args.product]

    if not products:
        print("No products found in Step-1 JSON. Nothing to do.", flush=True)
        return 0

    meta = load_product_meta()
    log(f"Products to process: {len(products)}")
    log(f"Cache: {'ON' if RESPECT_CACHE else 'OFF'}  |  MAX_LINKS={MAX_LINKS}  |  FETCH_TIMEOUT={FETCH_TIMEOUT}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = CONTRO_DIR / f"controversies_{ts}.json"

    all_out = []
    for i, product in enumerate(products, 1):
        log(f"[{i}/{len(products)}] {product}")
        links = search_multi(product, meta, MAX_LINKS)
        if args.verbose:
            log(f"  ↳ links={len(links)}; hosts={[l.get('host') for l in links]}", v=True)
        try:
            summary = summarize_with_gpt(client, product, links)
        except (RateLimitError, APIConnectionError, APIError) as e:
            summary = {"product": product, "error": True, "message": str(e), "sources": links}
        all_out.append(summary)
        time.sleep(0.2)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved → {out_path}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())


