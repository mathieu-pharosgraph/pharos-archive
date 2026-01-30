# -*- coding: utf-8 -*-
"""
33c_publish_issue_projections.py
Copy issues post-strat files into outputs/projections/{WAVE}/
"""
import os
from pathlib import Path
import pandas as pd

WAVE = os.environ.get("WAVE","2025-05-20")
POST = Path("outputs/mrp/posterior")
PROJ = Path(f"outputs/projections/{WAVE}")
PROJ.mkdir(parents=True, exist_ok=True)

# long form preferred
for lvl in ["bg","tract","county"]:
    src = POST / f"{WAVE}_{lvl}_issues.parquet"
    if src.exists():
        df = pd.read_parquet(src)
        df.to_parquet(PROJ / f"{lvl}_issues.parquet", index=False)
        df.to_csv(PROJ / f"{lvl}_issues.csv", index=False)
        print("Wrote", PROJ / f"{lvl}_issues.parquet")

cells = POST / f"{WAVE}_issues_cells.parquet"
if cells.exists():
    dfc = pd.read_parquet(cells)
    dfc.to_parquet(PROJ / "issues_cells.parquet", index=False)
    dfc.to_csv(PROJ / "issues_cells.csv", index=False)
    print("Wrote", PROJ / "issues_cells.parquet")
