#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 — Query LLMs (Chat Completions + JSON mode) for stakeholder perceptions
- Splits moral foundations into 10 positively oriented dimensions.
- Loads OPENAI_API_KEY (and optional SHUNT_MODEL) from secret.env if present.

pip install openai>=1.3.0 pandas openpyxl python-dotenv
"""

from __future__ import annotations
import os, json, time, random
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, RateLimitError, APIError

# ---------- CONFIG ----------
INPUT_FILE = "src/hydro/products - pediatric_hydro-encephalitis.xlsx"
OUTPUT_DIR = Path("outputs"); OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

load_dotenv("src/secret.env")  # loads OPENAI_API_KEY and optional SHUNT_MODEL
MODEL = os.getenv("SHUNT_MODEL", "gpt-4o")
STAKEHOLDERS = [
    "Parents of pediatric patients",
    "Patient advocacy groups",
    "Healthcare professionals (HCPs)",
    "Policymakers / Politicians",
]
MAX_RETRIES, BASE_DELAY, MAX_DELAY = 6, 1.5, 20.0
TEMPERATURE = 0.2
# ---------------------------

FOUNDATION_KEYS = [
    "care","harm","fairness","cheating","loyalty","betrayal",
    "authority","subversion","sanctity","degradation"
]

def read_products(path: str|Path) -> List[str]:
    try:
        df = pd.read_excel(path, engine="openpyxl")
    except Exception:
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    df.columns = [c.strip() if isinstance(c,str) else c for c in df.columns]
    col = "Product" if "Product" in df.columns else df.columns[0]
    products = (df[col].dropna().astype(str).map(str.strip).replace("", pd.NA).dropna().unique().tolist())
    if not products: raise ValueError("No products found.")
    return products

def make_prompt(product: str, stakeholder: str) -> str:
    return f"""
You are an expert in pediatric hydrocephalus treatment and medical-device perception.

Act as **{stakeholder}** evaluating **"{product}"**.

Return STRICT JSON with exactly these keys:
- "positives": list (max 5) of {{"point": str, "why": str}}
- "negatives": list (max 5) of {{"point": str, "why": str}}
- "visibility_score": integer 0–100 for how **top-of-mind** this product is **to {stakeholder}** today
- "moral_foundations": object with **0–10 scores where HIGHER = MORE FAVORABLE for the product**:
  {{
    "care": int,          // supports child/family well-being; high = empathetic/supportive design
    "harm": int,          // reduces complications/injury; high = safer/fewer revisions
    "fairness": int,      // equitable access/coverage; high = fair pricing & availability
    "cheating": int,      // avoids deception/compliance issues; high = transparent & compliant
    "loyalty": int,       // trusted/reliable for its community; high = dependable performance/support
    "betrayal": int,      // avoids abandoning users; high = honors commitments/warranty/service
    "authority": int,     // aligns with guidelines/regulators/experts; high = well-endorsed
    "subversion": int,    // beneficial disruption of harmful status quo; high = improves practice constructively
    "sanctity": int,      // protects purity/safety for children; high = avoids contamination/sterility risks
    "degradation": int    // protects dignity/experience; high = respectful design/UX
  }}
- "top_issues": list (max 3) of short strings

SCALES & CALIBRATION (be explicit; avoid safe middle scoring):
• **Visibility 0–100 (higher = more top-of-mind for {stakeholder})**
  90–100: ubiquitous / often first-mentioned; widely cited in guidelines/training
  75–89 : common / regularly encountered & discussed
  55–74 : moderate awareness / known but not prominent
  35–54 : niche / sporadically encountered
  0–34  : obscure / rarely seen
  Pick the bucket that truly fits; do **not** default to 75 when unsure.

• **Moral foundations 0–10 (higher = more favorable for the product)**
  5 = neutral. Use the **full range**. **Do not invert any dimension.**
  Dispersion rule: for each product, **≤2** dimensions may be **≥8** and **≥1** dimension should be **≤4** unless clearly justified.

EVIDENCE HINTS to differentiate scores:
- Safety/complications (infection/revision), anti-siphon/gravitational control, antibiotic-impregnation
- Programmability & MRI interactions; durability/long-term data
- Cost/coverage/access; training complexity; supply reliability
- Recalls/alerts/regulatory history; clarity of IFU
- Patient/parent usability; advocacy views

Output **JSON ONLY**—no extra text.
""".strip()



def backoff(attempt: int) -> None:
    delay = min(BASE_DELAY * (2**attempt), MAX_DELAY) + random.random()
    time.sleep(delay)

def call_openai_json(client: OpenAI, prompt: str) -> Dict[str,Any]:
    last_err = None
    for i in range(MAX_RETRIES):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                temperature=TEMPERATURE,
                response_format={"type":"json_object"},
                messages=[
                    {"role":"system","content":"You are a precise medical market research assistant. Output strictly valid JSON only."},
                    {"role":"user","content":prompt},
                ],
            )
            return json.loads(r.choices[0].message.content)
        except (RateLimitError, APIConnectionError) as e:
            last_err = e; print(f"[Retryable] {type(e).__name__}: {e} ({i+1}/{MAX_RETRIES})"); backoff(i)
        except APIError as e:
            if getattr(e,"status",500) >= 500:
                last_err = e; print(f"[Retryable 5xx] APIError: {e} ({i+1}/{MAX_RETRIES})"); backoff(i)
            else:
                raise
        except Exception as e:
            last_err = e; print(f"[Unknown] {type(e).__name__}: {e} ({i+1}/{MAX_RETRIES})"); backoff(i)
    raise last_err

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY missing. Add it to secret.env or your env.")
    client = OpenAI()
    products = read_products(INPUT_FILE)
    print(f"Found {len(products)} products.")
    out = OUTPUT_DIR / f"shunt_llm_analysis_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}Z.json"
    results: List[Dict[str,Any]] = []
    total = len(products)*len(STAKEHOLDERS); n=0

    for product in products:
        for stakeholder in STAKEHOLDERS:
            n += 1
            print(f"[{n}/{total}] {product} | {stakeholder}")
            prompt = make_prompt(product, stakeholder)
            try:
                data = call_openai_json(client, prompt)
            except Exception as e:
                data = {"error":True,"message":f"{type(e).__name__}: {e}"}
            results.append({
                "product": product,
                "stakeholder": stakeholder,
                "model": MODEL,
                "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds")+"Z",
                **data
            })
            time.sleep(0.6)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved {len(results)} records → {out}")

if __name__ == "__main__":
    main()
