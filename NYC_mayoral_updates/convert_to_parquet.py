#!/usr/bin/env python3
import os, json, re
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterable
import pandas as pd


# Make sure you have: pip install pandas pyarrow

# ---------- helpers ----------

_PRIMITIVES = (str, int, float, bool, type(None))

def _is_dictlike(x) -> bool:
    return isinstance(x, dict)

def _is_list_of_primitives(x) -> bool:
    return isinstance(x, list) and all(isinstance(v, _PRIMITIVES) for v in x)

def _sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Make df arrow-safe by expanding dicts with keys and JSON-encoding empty/complex nests."""
    if df is None or df.empty:
        return df

    df = df.copy()
    new_cols = {}
    drop_cols = []

    for col in list(df.columns):
        s = df[col]

        # Fast skip: no dicts/lists at all
        has_dict = s.map(_is_dictlike).any()
        has_list = s.map(lambda v: isinstance(v, list)).any()

        # --- handle dict columns ---
        if has_dict:
            # collect union of keys across dict rows
            union_keys = set()
            for v in s:
                if isinstance(v, dict):
                    union_keys.update(v.keys())

            if union_keys:
                # expand into separate columns
                for k in sorted(union_keys):
                    new_col = f"{col}__{k}"
                    new_cols[new_col] = s.map(lambda v: v.get(k) if isinstance(v, dict) else None)
                drop_cols.append(col)
            else:
                # all dicts are empty -> JSON-encode or set None
                df[col] = s.map(lambda v: None if v in ({}, None) else json.dumps(v, ensure_ascii=False))

        # --- handle list columns ---
        if has_list:
            # if list of primitives, leave as-is (arrow can handle list<item: string/double/bool>)
            # if list contains dicts or mixed types -> JSON-encode
            def _maybe_list_to_json(v):
                if not isinstance(v, list):
                    return v
                if _is_list_of_primitives(v):
                    return v  # keep native
                # list contains dicts or mixed -> encode
                try:
                    return json.dumps(v, ensure_ascii=False)
                except Exception:
                    return str(v)
            df[col] = s.map(_maybe_list_to_json)

        # --- mixed object columns with rogue types: stringify them ---
        if df[col].dtype == "object":
            # If there are still dicts after above, stringify
            if df[col].map(_is_dictlike).any():
                df[col] = df[col].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)

    # attach expanded dict columns
    for k, v in new_cols.items():
        df[k] = v
    # drop original dict columns we expanded
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True, errors="ignore")

    return df

def _exists(p: Path) -> bool: return p.exists() and p.stat().st_size > 0

def _first_existing(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if _exists(p): return p
    return None

def _read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p)

def _read_json_records(p: Path) -> List[Dict[str, Any]]:
    # Supports .jsonl (one JSON per line) and .json (single list/dict)
    if p.suffix.lower() == ".jsonl":
        out = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try: out.append(json.loads(line))
                except Exception: pass
        return out
    else:
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list): return obj
        if isinstance(obj, dict): return [obj]
        return []

def _json_normalize_list(objs: List[Dict[str, Any]], prefix: str = "", sep: str = ".") -> pd.DataFrame:
    if not objs: return pd.DataFrame()
    return pd.json_normalize(objs, sep=sep)

def _to_parquet(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = _sanitize_for_parquet(df)
    df.to_parquet(out_path, index=False)
    print(f"✓ wrote {out_path} rows={len(df)} cols={len(df.columns)}")

# ---------- 1) looker_export_ark_2nd.parquet ----------
def convert_looker_export():
    out = Path("looker_export_ark_2nd.parquet")
    src = _first_existing([Path("looker_export_ark_2nd.csv"),
                           Path("looker_export_ark_2nd.json"),
                           Path("outputs/looker_export_ark_2nd.csv")])
    if not src: 
        print(f"… skip {out} (no source)")
        return
    if src.suffix.lower() == ".csv":
        df = _read_csv(src)
    else:
        df = pd.DataFrame(_read_json_records(src))
    _to_parquet(df, out)

# ---------- 2) framing_contrast_ark_2nd.parquet ----------
def convert_framing_contrast():
    out = Path("framing_contrast_ark_2nd.parquet")
    src = _first_existing([Path("framing_contrast_ark_2nd.jsonl"),
                           Path("framing_contrast_ark_2nd.json"),
                           Path("outputs/framing_contrast_ark_2nd.jsonl")])
    if not src:
        print(f"… skip {out} (no source)")
        return
    rows = _read_json_records(src)
    df = pd.DataFrame(rows)
    _to_parquet(df, out)

# ---------- 3) structured_flat_ark_2nd.parquet ----------
def convert_structured_flat():
    """
    Expects enriched_structured_insights_ark_2nd.jsonl (from your DeepSeek run).
    Flattens the 'structured' field into columns.
    """
    out = Path("structured_flat_ark_2nd.parquet")
    src = _first_existing([Path("enriched_structured_insights_ark_2nd.jsonl"),
                           Path("enriched_structured_insights_ark_2nd.json"),
                           Path("structured_flat_ark_2nd.jsonl")])
    if not src:
        print(f"… skip {out} (no source)")
        return
    rows = _read_json_records(src)
    base_cols = ["candidate","issue","prompt_type","response","timestamp","ts_iso","model","provider"]
    flat_records = []
    for r in rows:
        rec = {k: r.get(k) for k in base_cols}
        payload = r.get("structured")
        if isinstance(payload, str):
            s = payload.replace("```json","").replace("```","").strip()
            try: payload = json.loads(s)
            except Exception: payload = {"structured_raw": s}
        if isinstance(payload, dict):
            for k,v in payload.items():
                rec[f"structured.{k}"] = v
        elif isinstance(payload, list):
            rec["structured_list"] = payload
        else:
            rec["structured_raw"] = payload
        flat_records.append(rec)
    df = pd.DataFrame(flat_records)
    _to_parquet(df, out)

# ---------- 4) framing_narratives_enriched_ark_2nd.parquet ----------
def convert_framing_narratives_enriched():
    out = Path("framing_narratives_enriched_ark_2nd.parquet")
    src = _first_existing([Path("framing_narratives_enriched_ark_2nd.jsonl"),
                           Path("framing_narratives_enriched_ark_2nd.json")])
    if not src:
        print(f"… skip {out} (no source)")
        return
    rows = _read_json_records(src)
    df = pd.DataFrame(rows)
    _to_parquet(df, out)

# ---------- 5) candidate_position_scores_ark_2nd_flat.parquet ----------
def convert_candidate_position_scores_flat():
    out = Path("candidate_position_scores_ark_2nd_flat.parquet")
    # likely source from scoring script
    src = _first_existing([Path("outputs/candidate_position_scores_ark_2nd.json"),
                           Path("candidate_position_scores_ark_2nd.json"),
                           Path("candidate_position_scores_ark_2nd.jsonl")])
    if not src:
        print(f"… skip {out} (no source)")
        return
    obj = _read_json_records(src)
    # Accept either dict mapping or list of dicts
    rows_long = []
    if obj and isinstance(obj[0], dict) and "candidate" in obj[0] and "issue_topic_affinities" in obj[0]:
        # Already in record form
        for rec in obj:
            cand = rec.get("candidate")
            issue = rec.get("issue")
            aff = rec.get("issue_topic_affinities") or {}
            if isinstance(aff, dict):
                for label, score in aff.items():
                    rows_long.append({"candidate": cand, "issue": issue, "label": label, "score": float(score)})
    elif obj and isinstance(obj[0], dict) and len(obj)==1 and "candidate" not in obj[0]:
        # single dict mapping candidate->issue->label->score
        nested = obj[0]
        for cand, issues in nested.items():
            for issue, aff in (issues or {}).items():
                for label, score in (aff or {}).items():
                    rows_long.append({"candidate": cand, "issue": issue, "label": label, "score": float(score)})
    elif obj and isinstance(obj[0], dict) and "results" in obj[0]:
        # fallback variant
        for rec in obj[0]["results"]:
            rows_long.append(rec)
    df = pd.DataFrame(rows_long)
    _to_parquet(df, out)

# ---------- 6) candidate_ideology_positions_ark_2nd.parquet ----------
def convert_candidate_ideology_positions():
    out = Path("candidate_ideology_positions_ark_2nd.parquet")
    # Usually from issue_position_clusters_ark_2nd.json
    src = _first_existing([Path("outputs/issue_position_clusters_ark_2nd.json"),
                           Path("issue_position_clusters_ark_2nd.json"),
                           Path("candidate_ideology_positions_ark_2nd.json")])
    if not src:
        print(f"… skip {out} (no source)")
        return
    obj = _read_json_records(src)
    # Expect {issue: [ {cluster_label, cluster_summary, includes: [...]}, ... ]}
    if obj and isinstance(obj[0], dict) and len(obj)==1:
        mapping = obj[0]
        rows = []
        for issue, clusters in mapping.items():
            for c in (clusters or []):
                lab = c.get("cluster_label","")
                summ = c.get("cluster_summary","")
                inc = c.get("includes", [])
                if isinstance(inc, list) and inc:
                    for label_included in inc:
                        rows.append({
                            "issue": issue,
                            "cluster_label": lab,
                            "cluster_summary": summ,
                            "includes": label_included
                        })
                else:
                    rows.append({
                        "issue": issue,
                        "cluster_label": lab,
                        "cluster_summary": summ,
                        "includes": None
                    })
        df = pd.DataFrame(rows)
    else:
        # fallback: flatten as-is
        df = pd.DataFrame(obj)
    _to_parquet(df, out)

# ---------- 7) candidate_moral_foundation_matrix_by_group_ark_2nd_flat.parquet ----------
def convert_moral_foundation_matrix_flat():
    out = Path("candidate_moral_foundation_matrix_by_group_ark_2nd_flat.parquet")
    src = _first_existing([Path("outputs/candidate_moral_foundation_matrix_by_group_ark_2nd.json"),
                           Path("candidate_moral_foundation_matrix_by_group_ark_2nd.json")])
    if not src:
        print(f"… skip {out} (no source)")
        return
    rows = _read_json_records(src)
    # rows: [{"candidate","group","scores": {"care":{"score":..,"justification":..}, ...}}]
    flat = []
    for r in rows:
        cand = r.get("candidate")
        grp = r.get("group")
        scores = r.get("scores") or {}
        if isinstance(scores, dict):
            for foundation, blk in scores.items():
                if isinstance(blk, dict):
                    flat.append({
                        "candidate": cand,
                        "group": grp,
                        "foundation": foundation,
                        "score": blk.get("score"),
                        "justification": blk.get("justification"),
                    })
    df = pd.DataFrame(flat)
    _to_parquet(df, out)

# ---------- 8) sociodemo_group_weights_ark_2nd.parquet ----------
def convert_sociodemo_group_weights():
    out = Path("sociodemo_group_weights_ark_2nd.parquet")
    src = _first_existing([Path("sociodemo_group_weights_ark_2nd.csv"),
                           Path("sociodemo_group_weights_ark_2nd.json"),
                           Path("outputs/sociodemo_group_weights_ark_2nd.csv"),
                           Path("outputs/sociodemo_group_weights_ark_2nd.json")])
    if not src:
        print(f"… skip {out} (no source)")
        return
    if src.suffix.lower() == ".csv":
        df = _read_csv(src)
    else:
        df = pd.DataFrame(_read_json_records(src))
    _to_parquet(df, out)

def main():
    convert_looker_export()
    convert_framing_contrast()
    convert_structured_flat()
    convert_framing_narratives_enriched()
    convert_candidate_position_scores_flat()
    convert_candidate_ideology_positions()
    convert_moral_foundation_matrix_flat()
    convert_sociodemo_group_weights()

if __name__ == "__main__":
    main()
