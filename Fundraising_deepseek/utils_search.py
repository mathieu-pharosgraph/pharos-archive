# src/Fundraising/utils_search.py
from typing import List, Dict
import os
import time
import requests
from tenacity import retry, wait_exponential_jitter, stop_after_attempt, retry_if_exception_type

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CSE_ID  = os.getenv("GOOGLE_CSE_ID")
NUM_SEARCH_RESULTS = int(os.getenv("NUM_SEARCH_RESULTS", "12"))

class GoogleSearchError(Exception):
    pass

@retry(
    retry=retry_if_exception_type(GoogleSearchError),
    wait=wait_exponential_jitter(initial=1, max=30),
    stop=stop_after_attempt(5),
    reraise=True,
)
# src/Fundraising/utils_search.py
def google_cse_search(query: str, *, date_restrict: str = None, num: int = NUM_SEARCH_RESULTS, news_mode: bool = False) -> List[Dict]:
    ...
    params = {
        "key": GOOGLE_API_KEY,
        "cx": GOOGLE_CSE_ID,
        "q": query,
        "num": min(max(num, 1), 10),
        "safe": "off",
    }
    if date_restrict:
        params["dateRestrict"] = date_restrict
    if news_mode:
        # Prefer news.google.com sources
        params["siteSearch"] = "news.google.com"
        params["siteSearchFilter"] = "i"  # include matches on this site

    url = "https://www.googleapis.com/customsearch/v1"
    try:
        r = requests.get(url, params=params, timeout=20)
        if r.status_code != 200:
            raise GoogleSearchError(f"Google CSE HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        items = data.get("items", []) or []
        results = []
        for it in items:
            results.append({
                "title": it.get("title", ""),
                "link": it.get("link", ""),
                "snippet": it.get("snippet", ""),
                "source": it.get("displayLink", ""),
            })
        return results
    except requests.RequestException as e:
        raise GoogleSearchError(str(e)) from e
