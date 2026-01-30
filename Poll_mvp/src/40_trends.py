# -*- coding: utf-8 -*-
import pandas as pd, numpy as np
from pathlib import Path

WDIR = Path('outputs/waves')
waves = sorted([p.name for p in WDIR.iterdir() if p.is_dir()])

rows=[]
for w in waves:
    fp = WDIR/f'{w}/approve_bg.parquet'
    if fp.exists():
        d = pd.read_parquet(fp)[['state','county','tract','block_group','approve']].copy()
        d['wave'] = w
        rows.append(d)
df = pd.concat(rows, ignore_index=True)

# County-level trend as an example
county = (df.assign(one=1)
            .groupby(['wave','state','county'], as_index=False)
            .agg(approve=('approve','mean')))
county = county.sort_values(['state','county','wave'])
county['approve_smooth'] = county.groupby(['state','county'])['approve'].transform(lambda s: s.ewm(alpha=0.5).mean())
county.to_parquet('outputs/trends/approve_by_county.parquet', index=False)

print('Wrote outputs/trends/approve_by_county.parquet')
