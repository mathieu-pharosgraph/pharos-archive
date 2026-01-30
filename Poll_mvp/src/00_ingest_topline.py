# -*- coding: utf-8 -*-
"""
Ipsos/Reuters specific ingester (May 20, 2025 deck).
- Locks onto three slides:
  (A) "President Donald Trump's Job Approval" + "Total Approve / Total Disapprove"
  (B) "... Job Approval" with party lines (Republicans / All Americans / Independents / Democrats)
  (C) "Most Important Problem Facing America" 4-column table.
Writes: outputs/waves/<DATE>/constraints.json
"""
import re, json, argparse
from pathlib import Path

import pandas as pd

try:
    import camelot
    HAVE_CAMELOT = True
except Exception:
    HAVE_CAMELOT = False
import re, pdfplumber
from statistics import mean
# ---------- helpers ----------
TITLE_JOB = r"president donald trump[’']?s job approval"
TITLE_ISSUES = r"most important problem facing america"

PARTY_LABELS = ["republicans", "all americans", "independents", "democrats"]
PARTY_CANON = {"republicans":"Republicans", "all americans":"All Americans",
               "independents":"Independents", "democrats":"Democrats"}

ISSUE_CANON = {
    r"econom(y|ic|y, unemployment, and jobs)": "economy",
    r"inflation|prices|cost of living": "inflation",
    r"immigration|border": "immigration",
    r"crime|corruption|public safety|violence|law and order": "crime",
    r"abortion|reproductive": "abortion",
    r"health\s*-?\s*care|healthcare system|health system|health-care": "healthcare",
    r"education|schools|student loan": "education",
    r"environment|climate|global warming": "climate",
    r"jobs|unemployment|wages": "jobs",
    r"guns|gun policy|2nd amendment": "guns",
    r"democracy|election integrity|voting rights|political extremism|threats to democracy": "democracy",
    r"housing|rent": "housing",
    r"deficit|debt": "deficit",
    r"foreign policy|wars?|israel|gaza|ukraine|russia|middle east|war and foreign conflicts": "foreign_policy",
    r"inequality and discrimination": "inequality and discrimination",
    r"energy issues": "energy issues",
    r"public health, disease, and illness": "public health, disease, and illness",
    r"tax(es)?": "taxes",
    r"morality": "morality",
    r"other": "other",
    r"don[’']?t know|don't know": "don't know",
    r"skipped": "skipped",
}

def canon_issue(label):
    lab = re.sub(r"[\u00AE\u2122®™]", "", (label or "")).lower().strip()
    for pat, can in ISSUE_CANON.items():
        if re.search(pat, lab, re.I):
            return can
    return re.sub(r"\s+", " ", lab)[:60]

def find_pages(pdf_path: Path, title_regex: str):
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, p in enumerate(pdf.pages, start=1):
            txt = (p.extract_text() or "").lower()
            if re.search(title_regex, txt, re.I):
                pages.append(i)
    return pages

# ---------- A) Total approve/disapprove from the time-series slide ----------
def extract_total_approval(pdf_path: Path):
    pages = find_pages(pdf_path, TITLE_JOB)
    approve = disapprove = None
    if not pages:
        return approve, disapprove, None, None

    # choose the page that explicitly contains both "Total Approve" and "Total Disapprove"
    with pdfplumber.open(pdf_path) as pdf:
        best = None
        for pn in pages:
            words = pdf.pages[pn-1].extract_words()
            texts = " ".join(w["text"].lower() for w in words)
            if "total approve" in texts and "total disapprove" in texts:
                best = pn
        target = best or pages[-1]

        words = pdf.pages[target-1].extract_words(x_tolerance=2, y_tolerance=2)
        def value_next_to(label_pat):
            cands = []
            for w in words:
                if re.search(label_pat, w["text"], re.I):
                    y_mid = (w["top"] + w["bottom"]) / 2
                    # find the closest % token to the right on roughly same row
                    neigh = [v for v in words
                             if "%" in v["text"] and v["x0"] > w["x1"] and abs(((v["top"]+v["bottom"])/2) - y_mid) < 8]
                    if neigh:
                        v = min(neigh, key=lambda t: t["x0"] - w["x1"])
                        try:
                            num = float(re.sub(r"[^0-9.]", "", v["text"]))
                            cands.append(num)
                        except Exception:
                            pass
            return cands[-1] if cands else None

        approve = value_next_to(r"\btotal\s+approve\b") or approve
        disapprove = value_next_to(r"\btotal\s+disapprove\b") or disapprove

        # try to pull MoE and n from tiny print (optional)
        page_text = pdf.pages[target-1].extract_text() or ""
        n = None
        m = re.search(r"\bn\s*=\s*([0-9,]+)\b", page_text, re.I)
        if m: n = int(m.group(1).replace(",", ""))
        moe = None
        m = re.search(r"(margin of error|moe)[^0-9\-+]*([±\+\-]?\s*\d+(?:\.\d+)?)", page_text, re.I)
        if m: moe = m.group(2).replace("±","").strip()

    return approve, disapprove, n, moe

# ---------- B) Party approval from party slide (rightmost percent per row) ----------
def extract_party_approval(pdf_path: Path):
    pages = find_pages(pdf_path, TITLE_JOB)
    if not pages:
        return {}
    with pdfplumber.open(pdf_path) as pdf:
        # pick the page that contains the four party labels simultaneously
        target = None
        for pn in pages:
            words = [w for w in pdf.pages[pn-1].extract_words()
                     if w.get("text")]
            lower = [w["text"].lower() for w in words]
            if all(any(lbl in s for s in lower) for lbl in PARTY_LABELS):
                target = pn
        target = target or pages[-1]
        words = pdf.pages[target-1].extract_words(x_tolerance=2, y_tolerance=2)

        def rightmost_pct_on_row(y_top, y_bottom):
            cands = []
            for w in words:
                if "%" in w["text"]:
                    y = (w["top"] + w["bottom"]) / 2
                    if (y_top - 8) <= y <= (y_bottom + 8):
                        try:
                            val = float(re.sub(r"[^0-9.]", "", w["text"]))
                            cands.append((w["x1"], val))
                        except Exception:
                            pass
            if cands:
                return max(cands, key=lambda t: t[0])[1]
            return None

        out = {}
        for w in words:
            s = w["text"].lower().strip()
            if s in PARTY_LABELS:
                val = rightmost_pct_on_row(w["top"], w["bottom"])
                if val is not None:
                    out[PARTY_CANON[s]] = val
        return out

# ---------- C) Issues table (All / Dem / Rep / Ind) ----------
def extract_issues_table(pdf_path: Path):
    pages = find_pages(pdf_path, TITLE_ISSUES)
    if not pages:
        return {"national": [], "by_party": {}}

    # try Camelot on those pages
    dfs = []
    if HAVE_CAMELOT:
        for pn in pages:
            for flv in ("lattice", "stream"):
                try:
                    t = camelot.read_pdf(str(pdf_path), pages=str(pn), flavor=flv, strip_text="\n")
                    dfs += [x.df for x in t]
                except Exception:
                    pass

    # Fallback with pdfplumber "line" tables (coarser)
    if not dfs:
        with pdfplumber.open(pdf_path) as pdf:
            for pn in pages:
                tab = pdf.pages[pn-1].extract_tables({"vertical_strategy":"lines",
                                                      "horizontal_strategy":"lines"})
                for tbl in tab or []:
                    dfs.append(pd.DataFrame(tbl))

    # Find a 4-column header table
    best = None
    for df in dfs:
        if df.shape[1] < 5:  # category + 4 columns
            continue
        firstrow = " ".join(df.iloc[0].astype(str).tolist()).lower()
        if ("all americans" in firstrow and "democrats" in firstrow and
            "republicans" in firstrow and "independents" in firstrow):
            best = df
            break
    if best is None:
        return {"national": [], "by_party": {}}

    # Normalize header
    df = best.copy().replace({None:""}).ffill(axis=1)
    header = df.iloc[0].astype(str).str.lower().tolist()
    body = df.iloc[1:].reset_index(drop=True)

    # Find column indices
    def col_idx(name):
        for j, h in enumerate(header):
            if name in h:
                return j
        return None
    c_cat = 0
    c_all = col_idx("all americans")
    c_dem = col_idx("democrats")
    c_rep = col_idx("republicans")
    c_ind = col_idx("independents")
    if None in (c_all, c_dem, c_rep, c_ind):
        return {"national": [], "by_party": {}}

    def parse_col(col_idx):
        out=[]
        for i in range(len(body)):
            label = str(body.iat[i, c_cat]).strip()
            pct_txt = str(body.iat[i, col_idx]).strip()
            m = re.search(r"(\d{1,2}(?:\.\d)?)", pct_txt)
            if not m: 
                continue
            pct = float(m.group(1))
            if not (0 < pct <= 100):
                continue
            can = canon_issue(label)
            out.append((can, pct))
        # keep highest pct per canon (dedupe header stripes)
        best={}
        for k,v in out:
            best[k]=max(best.get(k,0.0), v)
        arr=[{"issue":k,"label":k,"pct":v} for k,v in sorted(best.items(), key=lambda x:-x[1])]
        return arr

    national = parse_col(c_all)
    by_party = {
        "Democrats":   parse_col(c_dem),
        "Republicans": parse_col(c_rep),
        "Independents":parse_col(c_ind),
    }
    return {"national": national, "by_party": by_party}

# ---------- main ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--date", required=True)  # e.g., 2025-05-20
    args = ap.parse_args()

    pdf = Path(args.pdf)
    outdir = Path(f"outputs/waves/{args.date}"); outdir.mkdir(parents=True, exist_ok=True)

    appr, dis, n, moe = extract_total_approval(pdf)
    party_appr = extract_party_approval(pdf)
    issues = extract_issues_table(pdf)

    constraints = {
        "source": pdf.name,
        "wave_date": args.date,
        "n": n,
        "moe": moe,
        "national": {"approve_pct": appr, "disapprove_pct": dis},
        "by_party": {
            "Republicans": {"approve_pct": party_appr.get("Republicans")},
            "Democrats":   {"approve_pct": party_appr.get("Democrats")},
            "Independents":{"approve_pct": party_appr.get("Independents")},
            "All Americans":{"approve_pct": party_appr.get("All Americans")},
        },
        "issues": issues,
        "manual_overrides": {"by_age": {}, "by_gender": {}, "by_region": {}, "by_edu": {},
                             "issues_national": [], "issues_by_party": {}}
    }
    (outdir/"constraints.json").write_text(json.dumps(constraints, indent=2))
    print("Wrote", outdir/"constraints.json")
