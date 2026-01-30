# -*- coding: utf-8 -*-
"""
33d_issues_to_tiles.py
Build vector tiles for Issues:
  - bg_<WAVE>_issues_top.mbtiles  (top issue + top_share per BG)
  - bg_<WAVE>_issues_all.mbtiles  (one p_<slug> property per issue for "Selected issue")
"""

import os, subprocess
from pathlib import Path
import pandas as pd
import geopandas as gpd
import re

WAVE = os.environ.get("WAVE", "2025-05-20")
GEOM = Path("data/tiger/bg_2022.parquet")
OUT   = Path("tiles")
OUT.mkdir(parents=True, exist_ok=True)

# ---- load BG geometry ----
g = gpd.read_parquet(GEOM)[["GEOID","geometry"]].to_crs(4326)

# ---- load issues data (prefer projections) ----
cands = [
    Path(f"outputs/projections/{WAVE}/bg_issues.parquet"),
    Path(f"outputs/mrp/posterior/{WAVE}_bg_issues.parquet"),
    Path(f"outputs/projections/{WAVE}/bg_issues.csv")
]
src = next((p for p in cands if p.exists()), None)
if src is None:
    raise FileNotFoundError("Could not find issues file under outputs/projections or outputs/mrp/posterior")

df = pd.read_parquet(src) if src.suffix==".parquet" else pd.read_csv(src)

# normalize keys & value column
key_cols = [c for c in ["state","county","tract","block_group"] if c in df.columns]
if not key_cols:
    raise ValueError("Issues file must contain at least state/county/tract/block_group columns")
val_col = "p" if "p" in df.columns else ("prob" if "prob" in df.columns else ("share" if "share" in df.columns else None))
if val_col is None:
    # if wide form (one column per issue), melt:
    value_cols = [c for c in df.columns if c not in key_cols and pd.api.types.is_float_dtype(df[c])]
    if not value_cols:
        raise ValueError("Could not infer issue probabilities")
    df = df[key_cols + value_cols].melt(id_vars=key_cols, var_name="issue", value_name="p")
    val_col = "p"

# make GEOID
def zfill(x,w): 
    try: return str(int(float(x))).zfill(w)
    except Exception: return str(x).zfill(w)
df["GEOID"] = (
    df["state"].map(lambda x: zfill(x,2)) +
    df["county"].map(lambda x: zfill(x,3)) +
    df["tract"].map(lambda x: zfill(x,6)) +
    df["block_group"].map(lambda x: zfill(x,1))
)

# --- TOP ISSUE tiles ---
top = (df.loc[:, ["GEOID","issue",val_col]]
         .sort_values([ "GEOID", val_col], ascending=[True, False])
         .groupby("GEOID", as_index=False).first()
         .rename(columns={val_col:"top_share"}))

gj_top = g.merge(top, on="GEOID", how="left")
gj_top["top_share"] = gj_top["top_share"].clip(0,1).astype("float32")
geojson_top = OUT / f"bg_{WAVE}_issues_top.geojson"
mbtiles_top = OUT / f"bg_{WAVE}_issues_top.mbtiles"
(gj_top
   .rename(columns={"issue": "top_issue"})
   [["GEOID", "top_issue", "top_share", "geometry"]]
   .to_file(geojson_top, driver="GeoJSON"))

# --- ALL ISSUES tiles (one column per issue p_<slug>) ---
def slug(s): return re.sub(r"[^a-z0-9]+","_", str(s).lower()).strip("_")
wide = (df.assign(_slug=lambda d: d["issue"].map(slug))
          .pivot_table(index="GEOID", columns="_slug", values=val_col, aggfunc="mean", fill_value=0.0)
          .reset_index())
# prefix columns with p_
wide = wide.rename(columns={c: f"p_{c}" for c in wide.columns if c!="GEOID"})
gj_all = g.merge(wide, on="GEOID", how="left")
for c in gj_all.columns:
    if c.startswith("p_"):
        gj_all[c] = gj_all[c].clip(0,1).astype("float32")
geojson_all = OUT / f"bg_{WAVE}_issues_all.geojson"
mbtiles_all = OUT / f"bg_{WAVE}_issues_all.mbtiles"
gj_all.to_file(geojson_all, driver="GeoJSON")

# tippecanoe
common = ["-Z","3","-z","12","-B","3","-P","--extend-zooms-if-still-dropping",
          "--no-feature-limit","--no-tile-size-limit","--detect-shared-borders","--coalesce-densest-as-needed","--force"]

subprocess.check_call(["tippecanoe","-o", str(mbtiles_top), "-l", f"bg_{WAVE}_issues_top", *common, str(geojson_top)])
print("Wrote", mbtiles_top)

subprocess.check_call(["tippecanoe","-o", str(mbtiles_all), "-l", f"bg_{WAVE}_issues_all", *common, str(geojson_all)])
print("Wrote", mbtiles_all)
