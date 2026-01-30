# -*- coding: utf-8 -*-
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pathlib import Path

WAVE="2025-05-20"; WDIR=Path(f"outputs/waves/{WAVE}")

bg = pd.read_parquet(WDIR/'approve_bg.parquet')
issues = pd.read_parquet(WDIR/'issues_bg.parquet').pivot(index=['state','county','tract','block_group'],
                                                         columns='issue', values='share').reset_index().fillna(0)

ps = pd.read_parquet('data/acs/ps_frame_bg.parquet')[['state','county','tract','block_group','n_pop','age_band','sex','race_eth','edu']]
# simple structural features: proportion BA+, Hispanic, etc., per BG
struct = (ps.assign(is_bap=(ps.edu=='BAplus').astype(int),
                    is_hisp=(ps.race_eth=='Hispanic').astype(int))
            .groupby(['state','county','tract','block_group'], as_index=False)
            .agg(bap_share=('is_bap','mean'), hisp_share=('is_hisp','mean')))

X = bg.merge(issues, on=['state','county','tract','block_group']).merge(struct, on=['state','county','tract','block_group'])
features = ['approve'] + [c for c in issues.columns if c not in ('state','county','tract','block_group')] + ['bap_share','hisp_share']
Z = StandardScaler().fit_transform(X[features])

k = 14  # tune later (10–20)
km = KMeans(n_clusters=k, n_init=50, random_state=42)
X['seg_id'] = km.fit_predict(Z)

# Segment summaries
seg = (X.groupby('seg_id', as_index=False)
         .agg(size=('approve','count'),
              avg_approve=('approve','mean'),
              bap=('bap_share','mean'), hisp=('hisp_share','mean')))
seg.to_parquet(WDIR/'segments_summary.parquet', index=False)

# BG → segment map
X[['state','county','tract','block_group','seg_id']].to_parquet(WDIR/'segments_bg.parquet', index=False)
print('Wrote segments for', k, 'clusters')
