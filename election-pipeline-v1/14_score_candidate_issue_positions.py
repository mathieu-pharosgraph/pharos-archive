#!/usr/bin/env python3
# Step 14: Score candidate alignment to clustered issue positions (LLM)

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

# ----------------- errors & helpers -----------------

class RateLimited(Exception): ...
class TransientLLMError(Exception): ...

def _classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try:
        code = int(status) if status is not None else None
    except Exception:
        code = None
    if code == 429:
        raise RateLimited(str(e))
    if code is not None and 500 <= code < 600:
        raise TransientLLMError(str(e))
    return

def _norm_issue(s: str) -> str:
    """Normalize issue strings to reduce spurious mismatches (& vs and, whitespace, punctuation)."""
    if s is None:
        return ""
    t = s.strip().lower()
    t = t.replace("’", "'").replace("&", " and ")
    t = re.sub(r"\s+", " ", t)
    return t.strip(" .,:;–—-")

def _extract_array(s: str) -> List[Dict[str, Any]]:
    if not s:
        return []
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            return json.loads(s)
        except Exception:
            pass
    for seg in re.findall(r"\[[\s\S]*?\]", s):
        try:
            return json.loads(seg)
        except Exception:
            continue
    return []

# ----------------- LLM call -----------------

@retry(wait=wait_exponential(min=1, max=10),
       stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)),
       reraise=True)
def score_alignment(
    client: OpenAI,
    model: str,
    issue: str,
    response_text: str,
    labels_in_order: List[str],
    ctx_points: List[str],
) -> List[Dict[str, Any]]:
    """
    Ask the LLM to score how well the response aligns with each label (policy position) in the given order.
    Returns a list of dicts (same length & order): [{label, alignment_score, ideological_cluster, rationale}, ...]
    """
    prompt = f"""
You are evaluating how a candidate's statement aligns with each of the following policy positions on the issue: {issue}.

Return ONLY a JSON array (no text around it). The array must have the SAME LENGTH and SAME ORDER as the 'labels' list below.
Each element must be an object:
{{
  "label": "<exact label from labels[i]>",
  "alignment_score": 0.0..1.0,
  "ideological_cluster": "progressive" | "centrist" | "conservative" | null,
  "rationale": "<one concise sentence>"
}}

Candidate statement (focus on policy substance; ignore rhetoric and names):
{response_text}

labels:
{json.dumps(labels_in_order, ensure_ascii=False, indent=2)}

Context (optional, use only if relevant):
{os.linesep.join("- " + p for p in (ctx_points or [])[:8])}
""".strip()

    res = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return only valid JSON (an array). Do not add commentary."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=900,
        timeout=45,
    )
    raw = (res.choices[0].message.content or "").strip()
    arr = _extract_array(raw)

    # Build lookup by normalized label
    by_label: Dict[str, Dict[str, Any]] = {}
    for el in arr:
        if isinstance(el, dict) and isinstance(el.get("label"), str):
            key = _norm_issue(el["label"])
            try:
                score = float(el.get("alignment_score", 0.0))
            except Exception:
                score = 0.0
            by_label[key] = {
                "label": el["label"],
                "alignment_score": max(0.0, min(1.0, score)),
                "ideological_cluster": el.get("ideological_cluster"),
                "rationale": el.get("rationale", ""),
            }

    # Emit rows in the same order as input labels
    out: List[Dict[str, Any]] = []
    for lab in labels_in_order:
        key = _norm_issue(lab)
        picked = by_label.get(key)
        if picked:
            out.append({
                "label": lab,
                "alignment_score": picked["alignment_score"],
                "ideological_cluster": picked.get("ideological_cluster"),
                "rationale": picked.get("rationale", ""),
            })
        else:
            out.append({
                "label": lab,
                "alignment_score": 0.0,
                "ideological_cluster": None,
                "rationale": "",
            })
    return out

# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--env", default="src/secret.env")
    ap.add_argument("--base-url", default="https://api.deepseek.com")  # or your proxy endpoint
    ap.add_argument("--model", default="deepseek-chat")
    args = ap.parse_args()

    # Load env / client
    load_dotenv(args.env) or load_dotenv(find_dotenv())
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ No DEEPSEEK_API_KEY or OPENAI_API_KEY set (src/secret.env or env).", file=sys.stderr)
        sys.exit(2)
    client = OpenAI(api_key=api_key, base_url=args.base_url)

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    clusters_path  = run_dir / "issue_position_clusters.json"          # step 13
    responses_path = run_dir / "candidate_issue_responses_by_topic.json"  # step 11
    ctx_path       = run_dir / "context_generated.jsonl"               # optional (from step 2)
    out_json       = run_dir / "candidate_position_scores.json"
    out_parquet    = run_dir / "candidate_position_scores_flat.parquet"
    miss_path      = run_dir / "candidate_position_missing.json"
    err_path       = run_dir / "candidate_position_errors.json"

    print(f"▶️  Step 14 (alignment) for race={args.race_id} stamp={args.stamp}")
    print(f"   run_dir={run_dir}")

    # Input guards
    if not clusters_path.exists():
        print(f"❌ Missing {clusters_path}", file=sys.stderr); sys.exit(2)
    if not responses_path.exists():
        print(f"❌ Missing {responses_path}", file=sys.stderr); sys.exit(2)

    clusters = json.loads(clusters_path.read_text())
    cluster_index = {_norm_issue(k): v for k, v in clusters.items()}
    responses = json.loads(responses_path.read_text())

    print(f"   Issues in clusters: {len(clusters)} | Candidates in responses: {len(responses)}")

    # Optional context lookup
    ctx_index: Dict[tuple, List[str]] = {}
    if ctx_path.exists():
        for line in ctx_path.read_text().splitlines():
            if not line.strip(): continue
            try:
                rec = json.loads(line)
                key = (str(rec.get("candidate","")).strip(), _norm_issue(rec.get("issue","")))
                pts = rec.get("context_points") or []
                if pts: ctx_index[key] = [str(p) for p in pts]
            except Exception:
                pass

    matched_rows: List[Dict[str, Any]] = []
    missing: List[Dict[str, str]] = []
    errors:  List[Dict[str, Any]] = []

    for cand, issue_map in (responses or {}).items():
        if not isinstance(issue_map, dict):
            continue
        for issue, text in (issue_map or {}).items():
            if not text or not str(text).strip():
                continue

            key = _norm_issue(issue)
            positions = cluster_index.get(key)
            if not positions:
                # try & ↔ and swap
                alt_key = _norm_issue(issue.replace(" and ", " & "))
                positions = cluster_index.get(alt_key)
            if not positions:
                missing.append({"candidate": str(cand), "issue_seen": issue, "normalized": key})
                continue

            labels_in_order = [
                p.get("label") or p.get("name") or p.get("cluster_label", "")
                for p in (positions or [])
            ]
            ctx_points = ctx_index.get((str(cand).strip(), key), [])

            try:
                arr = score_alignment(
                    client=client,
                    model=args.model,
                    issue=issue,
                    response_text=str(text).strip(),
                    labels_in_order=labels_in_order,
                    ctx_points=ctx_points,
                )
                scores = [float(el.get("alignment_score", 0.0)) for el in arr]
                # informativeness weight: 0.5 * fraction>0 + 0.5 * mean score
                if labels_in_order:
                    frac = sum(1 for s in scores if s > 0.0) / len(labels_in_order)
                    avg  = sum(scores) / len(labels_in_order)
                    weight = 0.5 * frac + 0.5 * avg
                else:
                    weight = 0.0

                for el in arr:
                    matched_rows.append({
                        "race_id": args.race_id,
                        "candidate": str(cand),
                        "issue": issue,
                        "position_label": el.get("label",""),
                        "position_score": round(float(el.get("alignment_score", 0.0)), 4),
                        "weighted_score": round(float(el.get("alignment_score", 0.0)) * weight, 4),
                        "ideological_cluster": el.get("ideological_cluster"),
                        "rationale": el.get("rationale","")
                    })
                print(f"✓ aligned {cand} · {issue} — {len(arr)} positions (w={weight:.2f})")

            except (RateLimited, TransientLLMError) as ex:
                errors.append({"candidate": str(cand), "issue": issue, "error": f"retryable:{str(ex)}"})
                raise
            except Exception as ex:
                errors.append({"candidate": str(cand), "issue": issue, "error": str(ex)})
                continue

    if not matched_rows:
        miss_payload = {"race_id": args.race_id, "stamp": args.stamp, "unmatched": missing}
        miss_path.write_text(json.dumps(miss_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"❗ No (candidate, issue) pairs matched any cluster labels. See {miss_path}", file=sys.stderr)
        sys.exit(5)

    # Persist results
    df = pd.DataFrame(matched_rows)
    df.to_parquet(out_parquet, index=False)
    out_payload = {"race_id": args.race_id, "stamp": args.stamp, "generated_at": int(time.time()), "records": matched_rows}
    out_json.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✅ Wrote {len(matched_rows)} rows → {out_parquet}")
    print(f"✅ Wrote details → {out_json}")

    if errors:
        err_path.write_text(json.dumps({"errors": errors}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"⚠️ Some pairs failed; see {err_path}")

if __name__ == "__main__":
    main()
