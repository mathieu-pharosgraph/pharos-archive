#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, time, re
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from langdetect import detect
import praw
from openai import OpenAI

OUTPUT_DIR = Path("outputs")
SOC_DIR = OUTPUT_DIR / "controversies"; SOC_DIR.mkdir(parents=True, exist_ok=True)

SUBREDDITS = ["Hydrocephalus","medicine","AskDocs","Parenting","neurology","medical_devices","nursing"]
POST_LIMIT = 50
COMMENT_LIMIT = 20

load_dotenv("src/secret.env")
MODEL = os.getenv("SHUNT_MODEL","gpt-4o")

def latest_step1():
    files = sorted(OUTPUT_DIR.glob("shunt_llm_analysis_*.json"))
    if not files: raise FileNotFoundError("Run step 1 first.")
    return files[-1]

def read_products(path: Path):
    data = json.load(open(path,"r"))
    return sorted({r["product"] for r in data if isinstance(r,dict) and r.get("product")})

def sanitize_name(s: str) -> str:
    return re.sub(r"[®™©]", "", s).strip()

def probably_english(txt: str) -> bool:
    if not txt or len(txt) < 40: return True
    try: return detect(txt) == "en"
    except Exception: return True

def reddit_client():
    return praw.Reddit(
        client_id=os.getenv("REDDIT_CLIENT_ID"),
        client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
        user_agent=os.getenv("REDDIT_USER_AGENT") or "shunt-demo/0.1",
        check_for_async=False,
    )

def search_reddit_for_product(r: praw.Reddit, product: str):
    base = sanitize_name(product)
    # broaden query a bit
    terms = [f'"{base}" shunt', f'"{base}" valve', f'{base} hydrocephalus']
    results = []
    for sub in SUBREDDITS:
        sr = r.subreddit(sub)
        for q in terms:
            for p in sr.search(q, sort="relevance", time_filter="all", limit=POST_LIMIT//len(terms)):
                body = f"{p.title}\n\n{p.selftext or ''}"
                if not probably_english(body): continue
                item = {
                    "subreddit": sub,
                    "title": p.title,
                    "url": f"https://www.reddit.com{p.permalink}",
                    "score": int(p.score or 0),
                    "num_comments": int(p.num_comments or 0),
                    "created_utc": int(getattr(p, "created_utc", 0)),
                    "selftext": (p.selftext or "")[:4000],
                    "comments": []
                }
                # top comments
                p.comments.replace_more(limit=0)
                for c in list(p.comments[:COMMENT_LIMIT]):
                    txt = str(getattr(c, "body", ""))[:1500]
                    if txt and probably_english(txt):
                        item["comments"].append(txt)
                results.append(item)
            time.sleep(0.2)
    return results

def summarize_social(client: OpenAI, product: str, posts: list[dict]):
    sys = ("You are analyzing social discussion (Reddit). Use ONLY the provided content. "
           "Output strict JSON; be concise.")
    prompt = {
        "role": "user",
        "content": (
            f"Product: {product}\n\n"
            "From the posts/comments below, extract key *social topics* (concerns, praise, pain points, questions). "
            "Return JSON with:\n"
            "- product\n"
            "- topics: list of {label, who:'parents'|'hcp'|'advocacy'|'mixed', sentiment:-1..1, summary, "
            "  moral_impact:{care,harm,fairness,cheating,loyalty,betrayal,authority,subversion,sanctity,degradation}}\n"
            "- top_links: list of {title, url, subreddit, score}\n\n"
            f"POSTS:\n{json.dumps(posts)[:130000]}"
        ),
    }
    r = client.chat.completions.create(
        model=MODEL, temperature=0.3,
        response_format={"type":"json_object"},
        messages=[{"role":"system","content":sys}, prompt],
    )
    return json.loads(r.choices[0].message.content)

def main():
    if not (os.getenv("REDDIT_CLIENT_ID") and os.getenv("REDDIT_CLIENT_SECRET")):
        raise SystemExit("Missing Reddit creds in secret.env")
    client = OpenAI()
    r = reddit_client()
    products = read_products(latest_step1())
    out = []
    for i, p in enumerate(products, 1):
        print(f"[{i}/{len(products)}] Reddit scraping: {p}", flush=True)
        posts = search_reddit_for_product(r, p)
        if not posts:
            out.append({"product": p, "topics": [], "top_links": [], "note": "no matches"})
            continue
        summ = summarize_social(client, p, posts[:30])  # keep prompt small
        out.append(summ)
        time.sleep(0.3)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = SOC_DIR / f"social_reddit_{ts}.json"
    json.dump(out, open(path,"w"), indent=2, ensure_ascii=False)
    print(f"✅ Saved → {path}")

if __name__ == "__main__":
    main()
