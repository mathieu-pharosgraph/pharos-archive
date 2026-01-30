# -*- coding: utf-8 -*-
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.special import expit, logit

WAVE = "2025-05-20"
WAVE_DIR = Path(f"outputs/waves/{WAVE}"); WAVE_DIR.mkdir(parents=True, exist_ok=True)
C = json.loads((WAVE_DIR/'constraints.json').read_text())

PS = pd.read_parquet('data/acs/ps_frame_bg.parquet')  # from Step 2

# ---- 3A. Approval: prior + intercept shift to match topline ----
# Minimal prior: neutral intercept + a couple of main effects (swap in your learned priors later)
PRIORS = {
  'intercept': logit(0.5),
  'age_band': {'18-29':-0.1,'30-44':-0.05,'45-64':0.0,'65+':0.1},
  'sex': {'M':-0.02,'F':0.02},
  'race_eth': {'Hispanic':-0.05,'NH_White':0.0,'NH_Black':-0.1,'NH_Asian':0.05,'NH_Other':-0.02},
  'edu': {'HS_or_less':-0.05,'SomeCollege':0.0,'BAplus':0.06},
}



def prior_logit(row):
    z = PRIORS['intercept']
    z += PRIORS['age_band'][row.age_band]
    z += PRIORS['sex'][row.sex]
    z += PRIORS['race_eth'][row.race_eth]
    z += PRIORS['edu'][row.edu]
    return z

PS['logit_prior'] = PS.apply(prior_logit, axis=1)
PS['p_prior'] = expit(PS['logit_prior'])

# Intercept shift so weighted national mean matches the Ipsos topline
target_nat = C['national']['approve_pct']/100.0
mu_prior = np.average(PS['p_prior'], weights=PS['n_pop'])
delta = logit(target_nat) - logit(mu_prior)
PS['p_approve'] = expit(PS['logit_prior'] + delta)

bg = (PS.assign(pred=PS['p_approve']*PS['n_pop'])
        .groupby(['state','county','tract','block_group'], as_index=False)
        .agg(n_pop=('n_pop','sum'), approve_sum=('pred','sum')))
bg['approve'] = bg['approve_sum']/bg['n_pop']
bg[['state','county','tract','block_group','n_pop','approve']].to_parquet(WAVE_DIR/'approve_bg.parquet', index=False)

# ---- 3B. Issues (multinomial calibration to match national shares) ----
# Canonical label list (must match your Step-0 canonization)
ISSUES = sorted({r['issue'] for r in C['issues']['national']}) or ['economy','inflation','immigration','crime','healthcare']
# start with a flat prior (replace with learned logits per feature later if you have)
logits0 = pd.DataFrame({i:0.0 for i in ISSUES}, index=PS.index)

def softmax(df): 
    m = df.values.max(axis=1, keepdims=True)
    e = np.exp(df.values - m)
    p = e / e.sum(axis=1, keepdims=True)
    return pd.DataFrame(p, columns=df.columns, index=df.index)

P = softmax(logits0).copy()   # prior issue probs per cell

# national targets from constraints
q_nat = {r['issue']: r['pct']/100.0 for r in C['issues']['national'] if r['issue'] in P.columns}
# normalize to sum 1 over our set
s = sum(q_nat.values());  q_nat = {k:v/s for k,v in q_nat.items()} if s>0 else {k:1/len(ISSUES) for k in ISSUES}

# iterative proportional fitting on logits: find class offsets alpha_k so national weighted means match q_nat
alpha = {k:0.0 for k in ISSUES}
for _ in range(100):
    P_adj = softmax(logits0.add(pd.Series(alpha), axis=1))
    cur = dict(zip(ISSUES, (np.average(P_adj[k], weights=PS['n_pop']) for k in ISSUES)))
    err = max(abs(cur[k]-q_nat.get(k,0)) for k in ISSUES)
    if err < 1e-6: break
    # simple additive update in logit space
    for k in ISSUES:
        want = q_nat.get(k, 1/len(ISSUES))
        got  = max(1e-9, cur[k])
        alpha[k] += np.log(want/got)

P_final = softmax(logits0.add(pd.Series(alpha), axis=1))
# aggregate to BG
issue_bg = []
for k in ISSUES:
    tmp = (PS.assign(prod = P_final[k]*PS['n_pop'])
              .groupby(['state','county','tract','block_group'], as_index=False)
              .agg(n_pop=('n_pop','sum'), n_issue=('prod','sum')))
    tmp['issue'] = k
    tmp['share'] = tmp['n_issue']/tmp['n_pop']
    issue_bg.append(tmp[['state','county','tract','block_group','issue','share']])
issue_bg = pd.concat(issue_bg, ignore_index=True)
issue_bg.to_parquet(WAVE_DIR/'issues_bg.parquet', index=False)

print('Wrote', WAVE_DIR/'approve_bg.parquet', 'and', WAVE_DIR/'issues_bg.parquet')
