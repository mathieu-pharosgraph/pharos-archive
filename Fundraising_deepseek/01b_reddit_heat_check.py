# src/Fundraising/01b_reddit_heat_check.py
from __future__ import annotations
import os, math
from datetime import datetime, timezone
from typing import List, Dict

import praw
from tenacity import retry, wait_exponential_jitter, stop_after_attempt, retry_if_exception_type

# Sibling imports since you run this file directly via `python src/Fundraising/01b_reddit_heat_check.py`
from config_fundraising import load_config
from utils_fundraising import load_json, dump_json

# ---- Config via env (you can also set these in .env picked up by config_fundraising) ----
REDDIT_WINDOW_DAYS = int(os.getenv("REDDIT_WINDOW_DAYS", "7"))
REDDIT_MAX_POSTS_PER_QUERY = int(os.getenv("REDDIT_MAX_POSTS_PER_QUERY", "200"))

def utc_now_ts() -> float:
    return datetime.now(timezone.utc).timestamp()

def build_queries(topic: Dict, candidate: str, state: str, office: str) -> List[str]:
    """
    Build focused Reddit searches grounded in the press-validated topic.
    """
    title = topic.get("title", "")
    summary = topic.get("summary", "")
    base = [
        f'"{title}"',
        f'"{title}" {candidate}',
        f'"{title}" {state}',
        f'"{title}" {office}',
    ]
    # lightweight fallback on summary keywords
    keywords = " ".join(summary.split()[:6]).strip()
    if keywords:
        base.append(f"{keywords} {state}")

    seen, out = set(), []
    for q in base:
        q = q.strip()
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out[:5]

def score_post(p) -> Dict:
    age_hours = max((utc_now_ts() - float(getattr(p, "created_utc", 0))) / 3600.0, 1.0)
    ups = int(getattr(p, "ups", 0))
    comments = int(getattr(p, "num_comments", 0))
    velocity = (ups + comments) / age_hours
    return {
        "title": p.title,
        "subreddit": str(p.subreddit),
        "url": p.url,
        "permalink": f"https://www.reddit.com{getattr(p, 'permalink', '')}",
        "ups": ups,
        "comments": comments,
        "created_utc": float(getattr(p, "created_utc", 0)),
        "velocity": round(velocity, 3),
    }

class RedditTransientError(Exception):
    pass

@retry(
    retry=retry_if_exception_type(RedditTransientError),
    wait=wait_exponential_jitter(initial=1, max=20),
    stop=stop_after_attempt(5),
    reraise=True,
)
def reddit_search(reddit, query: str, after_ts: float, limit: int) -> List[Dict]:
    """
    Wrap PRAW search with retry to survive transient API hiccups.
    """
    try:
        out: List[Dict] = []
        for p in reddit.subreddit("all").search(query, sort="new", limit=limit):
            if float(getattr(p, "created_utc", 0)) >= after_ts:
                out.append(score_post(p))
        return out
    except Exception as e:
        # Retry on any transient error
        raise RedditTransientError(str(e))

def aggregate(posts: List[Dict]) -> Dict:
    if not posts:
        return {
            "total_posts": 0,
            "sum_velocity": 0.0,
            "top_velocity": 0.0,
            "sum_comments": 0,
            "unique_subreddits": [],
            "engagement_score": 0.0,
        }
    sum_vel = sum(p["velocity"] for p in posts)
    top_vel = max(p["velocity"] for p in posts)
    sum_com = sum(p["comments"] for p in posts)
    subs = {}
    for p in posts:
        subs[p["subreddit"]] = subs.get(p["subreddit"], 0) + 1
    top_subs = sorted(subs.items(), key=lambda x: x[1], reverse=True)[:10]

    # Composite engagement: log(volume) + top velocity + log(comments)
    engagement = (math.log1p(len(posts)) * 5.0) + (min(top_vel, 50) * 1.0) + (math.log1p(sum_com) * 3.0)
    return {
        "total_posts": len(posts),
        "sum_velocity": round(sum_vel, 3),
        "top_velocity": round(top_vel, 3),
        "sum_comments": int(sum_com),
        "unique_subreddits": [s for s, _ in top_subs],
        "engagement_score": round(engagement, 2),
    }

if __name__ == "__main__":
    cfg = load_config()

    # Ensure current_topics.json exists and has 'topics'
    topics_blob = load_json("current_topics.json")
    topics = topics_blob.get("topics")
    if not isinstance(topics, list):
        raise SystemExit("current_topics.json is missing 'topics' or it is not a list. Run 01_fetch_current_topics.py first.")

    # Init Reddit client
    reddit = praw.Reddit(
        client_id=os.getenv("REDDIT_CLIENT_ID"),
        client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
        user_agent=os.getenv("REDDIT_USER_AGENT", "fundraising-pipeline/1.0"),
    )

    after_ts = utc_now_ts() - REDDIT_WINDOW_DAYS * 24 * 3600
    results = []

    for t in topics:
        queries = build_queries(t, cfg["CANDIDATE_NAME"], cfg["RACE_STATE"], cfg["RACE_OFFICE"])
        posts_all: List[Dict] = []
        for q in queries:
            posts_all.extend(reddit_search(reddit, q, after_ts, limit=REDDIT_MAX_POSTS_PER_QUERY))

        agg = aggregate(posts_all)
        results.append({
            "topic_title": t.get("title", ""),
            "queries": queries,
            "aggregate": agg,
            "samples": sorted(posts_all, key=lambda x: x["velocity"], reverse=True)[:25],
        })

    dump_json({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_days": REDDIT_WINDOW_DAYS,
        "campaign": {
            "candidate": cfg["CANDIDATE_NAME"],
            "party": cfg["CANDIDATE_PARTY"],
            "office": cfg["RACE_OFFICE"],
            "state": cfg["RACE_STATE"],
        },
        "topics_count": len(topics),
        "topics": results,
    }, "reddit_heat.json")
