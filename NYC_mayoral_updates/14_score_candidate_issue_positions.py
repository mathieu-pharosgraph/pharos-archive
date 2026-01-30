#!/usr/bin/env python3
import os, json, re, argparse, time
import pandas as pd
from pathlib import Path
from dotenv import load, find_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from openai import OpenAI  # DeepSeek-compatible

# ------------ env/client ------------
def get_client(base_url: str, env_path: str) -> OpenAI:
    load(env_path) or load(find_dotenv(usecwd=True))
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY missing. Put it in src/secret.env or export it.")
    return OpenAI(api_key=key, base_url=base_url)

# ------------ helpers ---------------
def extract_json_array(text: str) -> list:
    if not text:
        return []
    s = text.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            return json.loads(s)
        except Exception:
            pass
    m = re.search(r"\[[\s\S]*?\]", s)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return []
    return []

class RateLimited(Exception): ...
class TransientLLMError(Exception): ...

def classify_exc(e: Exception):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    try:
        code = int(status) if status is not None else None
    except Exception:
        code = None
    if code in (401, 403, 429):
        raise RateLimited(str(e))
    if code is not None and 500 <= code < 600:
        raise TransientLLMError(str(e))
    raise e

def informativeness(scores: list[float], k: int) -> float:
    if not scores:
        return 0.0
    nz = sum(1 for s in scores if s and s > 0)
    cov = nz / max(1, k)
    mag = sum((s or 0.0) for s in scores) / max(1, len(scores))
    return max(0.2, min(1.0, 0.5 * cov + 0.5 * mag))  # floor to avoid wiping signal

@retry(wait=wait_exponential(min=1, max=10),
       stop=stop_after_attempt(4),
       retry=retry_if_exception_type((RateLimited, TransientLLMError)),
       reraise=True)
def score_alignment(client: OpenAI, model: str, issue: str, response_text: str,
                    positions: list[dict], ctx_points: list[str]) -> list[dict]:
    pos_lines = "\n".join(f'- {p.get("cluster_label","")}: {p.get("cluster_summary","")}' for p in positions)
    ctx_block = ""
    if ctx_points:
        ctx_block = "CONTEXT (use if relevant):\n" + "\n".join(f"- {p}" for p in ctx_points[:8]) + "\n\n"
    prompt = f"""
Assess how well the candidate's response aligns with each of the following positions on **{issue}**.

Candidate response (judge the policy content, ignore names):
{response_text}

Known positions (label: summary):
{pos_lines}

{ctx_block}
Return JSON array with one object **per position in the same order**:
[
  {{"label":"<exact label>","alignment_score":0.0..1.0,"ideological_cluster":"progressive|centrist|conservative"}},
  ...
]
If the response contains no signal for a position, use 0.0 for that position.
""".strip()

    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role":"system","content":"Return only JSON (no prose)."},
                      {"role":"user","content":prompt}],
            temperature=0.1, max_tokens=700, timeout=45
        )
        raw = (r.choices[0].message.content or "").strip()
        arr = extract_json_array(raw)
        by_label = {str(o.get("label","")).strip(): o for o in arr if isinstance(o, dict)}
        out = []
        for p in positions:
            lab = p.get("cluster_label","")
            o = by_label.get(lab, {})
            sc = o.get("alignment_score")
            try:
                sc = float(sc)
            except Exception:
                sc = 0.0
            out.append({
                "label": lab,
                "alignment_score": max(0.0, min(1.0, sc)),
                "ideological_cluster": (o.get("ideological_cluster") or o.get("ideological") or None),
            })
        return out
    except Exception as e:
        classify_exc(e)

# --------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="out/new_race_pipes")
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--env", default="src/secret.env")
    ap.add_argument("--base-url", default="https://d api.deepseek.com".replace(" ", ""))  # avoid editor wrapping
    ap.add_argument("--model", default="deepseek-chat")
    args = ap.parse_args()

    client = get_client(args.base_url, args.env)

    run_dir = Path(args.out_root) / args.race_id / args.stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    clusters_path  = run_dir / "issue_position_clusters.json"          # step 13
    responses_path = run_dir / "candidate_issue_responses_by_topic.json"  # step 11
    genctx_path    = run_dir / "context_generated.jsonl"               # optional (step 2)
    out_json       = run_dir / "candidate_position_scores.json"
    out_flat       = run_dir / "candidate_position_scores_flat.parquet"
    dbg_err        = run_dir / "candidate_position_scores_errors.jsonl"

    if not clusters_path.exists():
        raise FileNotFoundError(f"Missing {clusters_path} (run step 13).")
    if not responses_path.exists():
        raise FileNotFoundError(f"Missing {responses_path} (run step 11).")

    clusters = json.loads(clusters_path.read_text())
    cand_issue = json.loads(responses_path.read_text())

    # optional context map from step 2
    ctx_map = {}
    if genctx_path.exists():
        for line in genctx_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line: continue
            try:
                r = json.loads(line)
                key = (r.get("candidate"), r.get("issue"))
                pts = r.get("context_points") or []
                if isinstance(pts, list) and pts:
                    ctx_map[key] = [str(x).strip() for x in pts if str(x).strip()]
            except Exception:
                pass

    long_rows, flat_rows, errs = [], [], []

    for cand, issues in (cand_issue or {}).items():
        if not isinstance(issues, dict):
            continue
        for issue, response in (issues or {}).items():
            if not response or not str(response).strip():
                continue
            # normalize positions for this issue
            pos_list = clusters.get(issue) or []
            positions = []
            if isinstance(pos_list, list):
                for d in pos_list:
                    if isinstance(d, dict) and d.get("cluster_label"):
                        positions.append({"cluster_label": d["cluster_label"],
                                          "cluster_summary": d.get("cluster_summary","")})
            elif isinstance(pos_list, dict):
                for lab, summ in pos_list.items():
                    positions.append({"cluster_label": lab, "cluster_summary": str(summ)})

            if not positions:
                continue

            try:
                arr = score_alignment(
                    client, args.model, issue, str(response), positions,
                    ctx_map.get((cand, issue), [])
                )
                w = informativeness([x.get("alignment_score") for x in arr], len(positions))
                flat = [{
                    "race_id": args.race_id,
                    "candidate": cand,
                    "issue": issue,
                    "position_label": x["label"],
                    "position_score": round((x.get("alignment_score") or 0.0) * w, 4),
                    "ideological_cluster": x.get("ideological_cluster"),
                } for x in arr]
                flat_rows.extend(flat)
                long_rows.append({
                    "race_id": args.race_id,
                    "candidate": cand,
                    "issue": issue,
                    "positions": arr,
                    "informativeness": w,
                    "response": str(response),
                })
                print(f"✓ aligned {cand} / {issue} ({len(arr)} positions)")
                time.sleep(0.05)
            except Exception as e:
                errs.append(json.dumps({"candidate": cand, "issue": issue, "error": str(e)}) + "\n")

    out_json.write_text(json.dumps(long_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(flat_rows).to_parquet(out_flat, index=False)
    if errs:
        dbg_err.write_text("".join(errs), encoding="utf-8")

    print(f"✓ wrote {out_json} (bundles={len(long_rows)})")
    print(f"✓ wrote {out_flat} rows={len(flat_rows)})")
    if errs:
        print(f"⚠ wrote debug errors → {dbg_err}")

if __name__ == "__main__":
    main()
