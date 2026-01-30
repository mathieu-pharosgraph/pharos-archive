#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-glob", default="data/cbg/block_level_census_voting_*.csv")
    ap.add_argument("--out", default="data/cbg/block_level_census_voting_us.csv")
    args = ap.parse_args()

    files = sorted(Path(".").glob(args.inputs_glob))
    if not files:
        raise RuntimeError(f"No files matched {args.inputs_glob}")

    dfs = []
    for fp in files:
        df = pd.read_csv(fp)
        # ensure state_postal exists
        if "state_postal" not in df.columns:
            st = fp.stem.split("_")[-1].upper()   # ..._CO.csv → CO
            df["state_postal"] = st
        dfs.append(df)

    out_df = pd.concat(dfs, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"✅ Wrote national CBG file → {out_path} (rows={len(out_df)})")

if __name__ == "__main__":
    main()
