# -*- coding: utf-8 -*-
"""
00_ingest_from_xlsx.py  (robust header handling)
Reads issues.xlsx + approval.xlsx and writes outputs/waves/<DATE>/constraints.json
"""

import argparse, json, re
from pathlib import Path
import pandas as pd

# ---------- defaults (your paths) ----------
DEFAULT_ISSUES_XLSX = ("/Users/mathieutrepanier/Library/CloudStorage/"
    "GoogleDrive-mathieu@xthorizon.com/My Drive/PharosGraph/R&D/Share_of_model/data/polls_raw/issues.xlsx")
DEFAULT_APPROVAL_XLSX = ("/Users/mathieutrepanier/Library/CloudStorage/"
    "GoogleDrive-mathieu@xthorizon.com/My Drive/PharosGraph/R&D/Share_of_model/data/polls_raw/approval.xlsx")

PARTY_CANON = ["all americans", "democrats", "republicans", "independents"]

# ---------- helpers ----------
def norm(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.replace("\xa0", " ")  # NBSP → space
    return re.sub(r"\s+", " ", s).strip().lower()

def find_col(df: pd.DataFrame, candidates) -> str | None:
    cand = [norm(c) for c in (candidates if isinstance(candidates, (list, tuple)) else [candidates])]
    for c in df.columns:
        if norm(c) in cand:
            return c
    return None

def parse_pct(x):
    if x is None: return None
    s = str(x)
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s)
    return float(m.group(1)) if m else None

def canon_issue(label: str) -> str:
    lab = norm(label)
    MAP = {
        r"economy.*jobs": "economy",
        r"war.*foreign": "foreign_policy",
        r"immigration": "immigration",
        r"terrorism.*extremism": "terrorism and extremism",
        r"health\s*care|healthcare system|health system": "healthcare",
        r"public health.*illness": "public health, disease, and illness",
        r"energy issues": "energy issues",
        r"morality": "morality",
        r"education": "education",
        r"crime|corruption": "crime",
        r"environment|climate": "climate",
        r"inequality.*discrimination": "inequality and discrimination",
        r"abortion": "abortion",
        r"political extremism.*democracy|threats to democracy|democracy": "democracy",
        r"don.?t know": "don't know",
        r"skipped": "skipped",
        r"other": "other",
    }
    for pat, key in MAP.items():
        if re.search(pat, lab, re.I): return key
    return re.sub(r"\s+", " ", lab)[:60]

# ---------- readers ----------
def read_issues(path: str, debug=False):
    df = pd.read_excel(path)

    # try to locate the "Issue" column robustly
    col_issue = find_col(df, ["issue", "topic", "question", "most important problem", "most important issue"])
    if col_issue is None:
        # if the first column is 'Unnamed: 0' (typical when saving from CSV/Excel), use it
        if norm(df.columns[0]).startswith("unnamed"):
            col_issue = df.columns[0]
        else:
            # last resort: take the first column
            col_issue = df.columns[0]

    # party columns: match by normalized label
    party_cols = {}
    for c in df.columns:
        nc = norm(c)
        if nc in PARTY_CANON:
            party_cols[nc] = c

    if debug:
        print("[issues] detected issue col:", col_issue)
        print("[issues] detected party cols:", {k: party_cols[k] for k in sorted(party_cols)})

    out_nat = []
    out_party = {}

    # where to read national from
    nat_key = None
    for k in ("all americans", "all american", "all adults", "all"):
        if k in party_cols:
            nat_key = k
            break

    for _, row in df.iterrows():
        issue_label = str(row[col_issue]).strip()
        if not issue_label or issue_label.lower() == "nan":
            continue
        canon = canon_issue(issue_label)

        # national (All Americans)
        if nat_key:
            v = parse_pct(row.get(party_cols[nat_key]))
            if v is not None:
                out_nat.append({"issue": canon, "label": issue_label, "pct": v})

        # by-party
        for pcanon in ("democrats", "republicans", "independents"):
            if pcanon in party_cols:
                v = parse_pct(row.get(party_cols[pcanon]))
                if v is not None:
                    out_party.setdefault(pcanon.title(), []).append(
                        {"issue": canon, "label": issue_label, "pct": v}
                    )

    out_nat.sort(key=lambda x: -x["pct"])
    for k in list(out_party.keys()):
        out_party[k].sort(key=lambda x: -x["pct"])

    return {
        "national": out_nat,
        "by_party": out_party  # keys like "Democrats", "Republicans", "Independents"
    }

def read_approval(path: str, debug=False):
    df = pd.read_excel(path)

    col_group = find_col(df, ["group", "segment"])
    col_app = find_col(df, ["approve", "approval", "approve %", "approve pct"])
    col_dis = find_col(df, ["disapprove", "disapproval", "disapprove %", "disapprove pct"])

    if col_group is None:
        raise ValueError("Approval sheet must have a 'Group' column (or equivalent).")

    if debug:
        print("[approval] cols:", {"group": col_group, "approve": col_app, "disapprove": col_dis})

    nat_approve = nat_disapprove = None
    by_party = {"Republicans": None, "Democrats": None, "Independents": None, "All Americans": None}

    for _, row in df.iterrows():
        g = str(row[col_group]).strip()
        if not g or g.lower() == "nan":
            continue
        g_norm = norm(g)  # for matching

        a = parse_pct(row.get(col_app)) if col_app else None
        d = parse_pct(row.get(col_dis)) if col_dis else None

        if g_norm in {"all americans", "all american", "all adults", "all"}:
            if a is not None: nat_approve = a
            if d is not None: nat_disapprove = d

        if g_norm == "republicans" and a is not None: by_party["Republicans"] = a
        if g_norm == "democrats"   and a is not None: by_party["Democrats"] = a
        if g_norm == "independents" and a is not None: by_party["Independents"] = a
        if g_norm in {"all americans", "all american"} and a is not None:
            by_party["All Americans"] = a

    return nat_approve, nat_disapprove, by_party

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--issues-xlsx", default=DEFAULT_ISSUES_XLSX)
    ap.add_argument("--approval-xlsx", default=DEFAULT_APPROVAL_XLSX)
    ap.add_argument("--date", required=True)
    ap.add_argument("--n", type=int)
    ap.add_argument("--moe", type=str)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    issues = read_issues(args.issues_xlsx, debug=args.debug)
    nat_approve, nat_disapprove, by_party = read_approval(args.approval_xlsx, debug=args.debug)

    outdir = Path(f"outputs/waves/{args.date}")
    outdir.mkdir(parents=True, exist_ok=True)

    constraints = {
        "source": f"{Path(args.issues_xlsx).name} + {Path(args.approval_xlsx).name}",
        "wave_date": args.date,
        "n": args.n,
        "moe": args.moe,
        "national": {"approve_pct": nat_approve, "disapprove_pct": nat_disapprove},
        "by_party": {k: ({"approve_pct": v} if v is not None else {}) for k, v in by_party.items()},
        "issues": {"national": issues["national"], "by_party": issues["by_party"]},
        "manual_overrides": {
            "by_age": {}, "by_gender": {}, "by_region": {}, "by_edu": {},
            "issues_national": [], "issues_by_party": {}
        }
    }

    (outdir / "constraints.json").write_text(json.dumps(constraints, indent=2))
    print(f"Wrote {outdir/'constraints.json'}")

if __name__ == "__main__":
    main()
