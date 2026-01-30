#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cbg-file", default="data/cbg/block_level_census_voting_us.csv")
    ap.add_argument("--cd-crosswalk", default="data/crosswalks/block_to_cd118.csv")
    ap.add_argument("--out", default="data/cbg/block_level_census_voting_us_with_cd.csv")
    args = ap.parse_args()

    cbg = pd.read_csv(args.cbg_file)
    xwalk = pd.read_csv(args.cd_crosswalk)

    merged = cbg.merge(
        xwalk[["block_group","cd118"]],
        on="block_group",
        how="left",
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"✅ Wrote CBG+CD file → {out_path} (rows={len(merged)})")

if __name__ == "__main__":
    main()
