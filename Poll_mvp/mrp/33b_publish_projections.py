# -*- coding: utf-8 -*-
"""
33b_publish_projections.py
Copy/convert posterior files to the app's projections folder structure.
"""
import os
from pathlib import Path
import pandas as pd

WAVE = os.environ.get("WAVE","2025-05-20")
POST = Path("outputs/mrp/posterior")
PROJ = Path(f"outputs/projections/{WAVE}")
PROJ.mkdir(parents=True, exist_ok=True)

# ---- BG (available now) ----
src_bg = POST / f"{WAVE}_bg_approval.parquet"
if not src_bg.exists():
    raise FileNotFoundError(f"Missing {src_bg}. Run 32_mrp_poststrat.py first.")

bg = pd.read_parquet(src_bg)
# Make sure the app gets an 'approve' 0..1 column
bg = bg.rename(columns={"mean":"approve"})
if "approve" not in bg.columns:
    raise ValueError("No 'mean' column to map -> 'approve'")

out_bg_pq = PROJ / "bg_approval.parquet"
out_bg_csv = PROJ / "bg_approval.csv"
bg.to_parquet(out_bg_pq, index=False)
bg.to_csv(out_bg_csv, index=False)
print("Wrote", out_bg_pq, "and", out_bg_csv)

# ---- Tract/County (optional; write placeholders if not ready) ----
# If/when you add tract/county poststrat:
# for lvl in ["tract","county"]:
#     src = POST / f"{WAVE}_{lvl}_approval.parquet"
#     if src.exists():
#         df = pd.read_parquet(src).rename(columns={"mean":"approve"})
#         df.to_parquet(PROJ / f"{lvl}_approval.parquet", index=False)
#         df.to_csv(PROJ / f"{lvl}_approval.csv", index=False)
#         print("Wrote", PROJ / f"{lvl}_approval.parquet")
