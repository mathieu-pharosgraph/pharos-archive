#!/usr/bin/env python3
import numpy as np
import pandas as pd
import arviz as az
from pathlib import Path
from scipy.stats import norm

# -------- Paths --------
RAKED = Path("outputs/mrp/cbg_raked_cells.parquet")
MODELD = Path("outputs/mrp/models")
OUTD   = Path("outputs/mrp/cbg_estimates")
OUTD.mkdir(parents=True, exist_ok=True)

# -------- Load raked micro-cells --------
raked = pd.read_parquet(RAKED)

# --- ensure raked has state_postal ---
if "state_postal" not in raked.columns:
    # try to pull from a cbg→state mapping if you saved it with marginals
    try:
        cbg_map = pd.read_parquet("outputs/mrp/cbg_marginals.parquet")[["cbg_id","state_postal"]].drop_duplicates("cbg_id")
        raked = raked.merge(cbg_map, on="cbg_id", how="left")
    except Exception:
        # last-resort: derive from CBG FIPS (first 2 digits) with a static map
        FIPS2POSTAL = {
            "01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE",
            "11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA",
            "20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI","27":"MN",
            "28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ","35":"NM",
            "36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI",
            "45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA",
            "54":"WV","55":"WI","56":"WY","72":"PR"
        }
        if "cbg_id" not in raked.columns:
            raise ValueError("raked is missing both state_postal and cbg_id, can’t derive state.")
        raked["state_postal"] = raked["cbg_id"].astype(str).str[:2].map(FIPS2POSTAL)

# --- bring in state covariates used in the fit ---
state_inc = pd.read_parquet("outputs/mrp/state_income_acs.parquet")[["state_postal","state_income_z"]]
state_urb = pd.read_parquet("outputs/mrp/state_urban_index_acs.parquet")[["state_postal","state_urban_z"]]
raked = (
    raked.merge(state_inc, on="state_postal", how="left")
         .merge(state_urb, on="state_postal", how="left")
)
# bring state two-party GOP z into raked cells
state_gop = pd.read_parquet("outputs/mrp/state_gop_2p.parquet")[["state_postal","state_gop_2p_z"]]
raked = raked.merge(state_gop, on="state_postal", how="left")
raked["state_gop_2p_z"] = raked["state_gop_2p_z"].fillna(0.0)

# fill any holes (should be rare)
raked["state_income_z"] = raked["state_income_z"].fillna(0.0)
raked["state_urban_z"]  = raked["state_urban_z"].fillna(0.0)

# Expected columns:
#   cbg_id, w_raked,
#   age_bin, sex, race_eth, edu_bin, income_bin, married, owner,
#   state_income_z, state_urban_z
need_cols = [
    "cbg_id", "w_raked",
    "age_bin","sex","race_eth","edu_bin","income_bin","married","owner",
    "state_income_z","state_urban_z","state_postal","state_gop_2p_z"  # add these two
]
missing = [c for c in need_cols if c not in raked.columns]
if missing:
    raise ValueError(f"Raked cells missing columns: {missing}")

# Enforce factor levels (must match training)
LEVELS = {
    "age_bin":    ["18-29","30-44","45-64","65+"],  # baseline: 18-29
    "sex":        ["Female","Male"],                 # baseline: Female
    "race_eth":   ["Asian","Black","Latino","Other","White"],  # baseline: Asian
    "edu_bin":    ["BAplus","HS_or_less","SomeCollege"],       # baseline: BAplus
    "income_bin": ["high","low","mid"],                          # baseline: high
    "married":    ["married","other"],                           # baseline: married
    "owner":      ["owner","renter"],                            # baseline: owner
}

for col, levels in LEVELS.items():
    raked[col] = pd.Categorical(raked[col].astype(str), categories=levels, ordered=(col=="age_bin"))

# =========================
# LOW-RAM AGGREGATE PIPELINE
# =========================
import pyarrow.dataset as ds
from scipy.special import erf
def Phi(x):  # standard normal CDF via erf
    return 0.5*(1.0+erf(x/np.sqrt(2.0)))

# -------- Load PID7 posterior (cumulative-probit) --------
idata_pid = az.from_netcdf(MODELD / "pid7_idata.nc")
post = idata_pid.posterior  # xarray Dataset

def mean_term(name):
    if name not in post:
        return None
    return post[name].mean(dim=("chain","draw"))

# Posterior means
b_age   = mean_term("age_bin");      b_sex  = mean_term("sex");     b_race = mean_term("race_eth")
b_edu   = mean_term("edu_bin");      b_inc  = mean_term("income_bin")
b_mar   = mean_term("married");      b_own  = mean_term("owner")
b_sinc  = mean_term("state_income_z"); b_surb = mean_term("state_urban_z"); b_gop = mean_term("state_gop_2p_z")
taus    = mean_term("threshold")
if taus is None or np.asarray(taus).shape[-1] != 6:
    raise ValueError("Expected 'threshold' with length 6 in posterior means (ordered model).")

def _to_float(x, d=0.0):
    if x is None: return float(d)
    try: return float(np.asarray(x).item())
    except Exception: return float(x)

def to_np(x): return None if x is None else np.asarray(x)

b_sinc_f = _to_float(b_sinc); b_surb_f = _to_float(b_surb); b_gop_f = _to_float(b_gop)
b_age_np  = to_np(b_age);  b_sex_np  = to_np(b_sex);  b_race_np = to_np(b_race)
b_edu_np  = to_np(b_edu);  b_inc_np  = to_np(b_inc);  b_mar_np  = to_np(b_mar);  b_own_np = to_np(b_own)
taus_np   = to_np(taus)

# Build level-index maps
def idx_map(term_name, levels_full):
    da = mean_term(term_name)
    if da is None or da.ndim == 0: return {}, []
    lvl_coord = [d for d in da.dims if d not in ("chain","draw")][0]
    levels_in_beta = list(da.coords[lvl_coord].values)
    mapping = {L: (levels_in_beta.index(L) if L in levels_in_beta else None) for L in levels_full}
    return mapping, levels_in_beta
idx_age_map,_  = idx_map("age_bin",    LEVELS["age_bin"])
idx_sex_map,_  = idx_map("sex",        LEVELS["sex"])
idx_race_map,_ = idx_map("race_eth",   LEVELS["race_eth"])
idx_edu_map,_  = idx_map("edu_bin",    LEVELS["edu_bin"])
idx_inc_map,_  = idx_map("income_bin", LEVELS["income_bin"])

# State RE
re_sig   = mean_term("1|state_postal_sigma"); re_sig_f = _to_float(re_sig, 0.0)
re_off_m = idata_pid.posterior["1|state_postal_offset"].mean(dim=("chain","draw"))
lvl_dim = [d for d in re_off_m.dims if d not in ("chain","draw")]
if not lvl_dim: raise RuntimeError("No level dim for state RE.")
lvl_dim = lvl_dim[0]
def _norm(v): 
    try: return v.decode() if isinstance(v,(bytes,bytearray)) else str(v)
    except Exception: return str(v)
re_map = {_norm(st): float(re_off_m.sel({lvl_dim: st}).values)
          for st in list(re_off_m.coords[lvl_dim].values)}

# OPTIONAL CBG covariate gammas (post-hoc) — same values you used
gamma_income = 0.30; gamma_urban = -0.15; gamma_ruca = -0.15; gamma_ba = 0.24
try:
    cbg_cov = pd.read_parquet("outputs/mrp/cbg_covariates.parquet")[["cbg_id","cbg_income_z","cbg_urban_z","ruca_z","pct_ba_z"]]
    cov_map = cbg_cov.set_index("cbg_id").to_dict(orient="index")
except Exception:
    cov_map = {}

# ---------- CBG aggregators ----------
from collections import defaultdict
cbg_sum   = defaultdict(lambda: np.zeros(7, dtype=np.float64))  # Σ w·p_k
cbg_W     = defaultdict(float)                                  # Σ w
cbg_state = {}

# ---------- Stream raked with pyarrow.dataset ----------
cols_needed = ["cbg_id","w_raked","age_bin","sex","race_eth","edu_bin","income_bin","married","owner","state_postal"]

# --- preload state covariate maps (since not in the Parquet) ---
_state_inc_df = pd.read_parquet("outputs/mrp/state_income_acs.parquet")[["state_postal","state_income_z"]]
_state_urb_df = pd.read_parquet("outputs/mrp/state_urban_index_acs.parquet")[["state_postal","state_urban_z"]]
_state_gop_df = pd.read_parquet("outputs/mrp/state_gop_2p.parquet")[["state_postal","state_gop_2p_z"]].fillna({"state_gop_2p_z":0.0})

STATE_INCOME_MAP = dict(zip(_state_inc_df["state_postal"].astype(str), _state_inc_df["state_income_z"].astype(float)))
STATE_URBAN_MAP  = dict(zip(_state_urb_df["state_postal"].astype(str), _state_urb_df["state_urban_z"].astype(float)))
STATE_GOPZ_MAP   = dict(zip(_state_gop_df["state_postal"].astype(str), _state_gop_df["state_gop_2p_z"].astype(float)))

# --- convert int codes -> string labels using known LEVELS order ---
def codes_to_labels(codes: np.ndarray, levels: list[str]) -> np.ndarray:
    # codes can be int8; map 0..len(levels)-1 to labels; others to baseline (levels[0])
    out = np.empty(codes.shape[0], dtype=object)
    L = len(levels)
    # fast vectorized mask
    ok = (codes >= 0) & (codes < L)
    out[ok]  = np.array(levels, dtype=object)[codes[ok]]
    out[~ok] = levels[0]
    return out

scanner = ds.dataset(str(RAKED)).scanner(columns=cols_needed, batch_size=100_000)

for batch in scanner.to_batches():
    dfb = batch.to_pandas()

    # factor columns may arrive as int8 codes; convert codes -> labels using LEVELS
    for col, levels in LEVELS.items():
        if np.issubdtype(dfb[col].dtype, np.integer):
            dfb[col] = codes_to_labels(dfb[col].to_numpy(), levels)
        else:
            dfb[col] = pd.Categorical(dfb[col].astype(str), categories=levels, ordered=(col=="age_bin"))

    w = dfb["w_raked"].to_numpy(np.float64, copy=False)
    N = len(dfb); eta = np.zeros(N, dtype=np.float64)

    # add factor effects (now strings, as the model coefficients expect)
    def add_factor(series, m, beta):
        """Add a factor's posterior-mean effects to eta, handling None indices safely."""
        if beta is None:
            return
        vals = series.astype(str).to_numpy()

        # Map each level to its beta index (None → -1 sentinel)
        def _idx(v):
            j = m.get(v, -1)
            return -1 if (j is None) else int(j)

        idxs = np.fromiter((_idx(v) for v in vals), dtype=np.int32, count=len(vals))
        mask = idxs >= 0
        if mask.any():
            eta[mask] += np.asarray(beta, dtype=np.float64)[idxs[mask]]



    add_factor(dfb["age_bin"],    idx_age_map,  b_age_np)
    add_factor(dfb["sex"],        idx_sex_map,  b_sex_np)
    add_factor(dfb["race_eth"],   idx_race_map, b_race_np)
    add_factor(dfb["edu_bin"],    idx_edu_map,  b_edu_np)
    add_factor(dfb["income_bin"], idx_inc_map,  b_inc_np)

    if b_mar_np is not None:
        eta += float(np.asarray(b_mar_np).item()) * (dfb["married"].astype(str).to_numpy()=="other")
    if b_own_np is not None:
        eta += float(np.asarray(b_own_np).item()) * (dfb["owner"].astype(str).to_numpy()=="renter")

    # map state covariates from preloaded dicts (they are not in the Parquet)
    st_series = dfb["state_postal"].astype(str)
    z_state_inc = np.array([STATE_INCOME_MAP.get(s, 0.0) for s in st_series], dtype=np.float64)
    z_state_urb = np.array([STATE_URBAN_MAP.get(s, 0.0)  for s in st_series], dtype=np.float64)
    z_state_gop = np.array([STATE_GOPZ_MAP.get(s, 0.0)   for s in st_series], dtype=np.float64)

    eta += b_sinc_f * z_state_inc
    eta += b_surb_f * z_state_urb
    eta += b_gop_f  * z_state_gop

    # optional CBG covariate shift
    if cov_map:
        z_income = np.array([cov_map.get(cid, {}).get("cbg_income_z", 0.0) for cid in dfb["cbg_id"]], dtype=np.float64)
        z_urban  = np.array([cov_map.get(cid, {}).get("cbg_urban_z", 0.0) for cid in dfb["cbg_id"]], dtype=np.float64)
        z_ruca   = np.array([cov_map.get(cid, {}).get("ruca_z", 0.0)       for cid in dfb["cbg_id"]], dtype=np.float64)
        z_ba     = np.array([cov_map.get(cid, {}).get("pct_ba_z", 0.0)     for cid in dfb["cbg_id"]], dtype=np.float64)
        eta += gamma_income*z_income + gamma_urban*z_urban + gamma_ruca*z_ruca + gamma_ba*z_ba

    # state random intercept
    st_re = st_series.map(re_map).fillna(0.0).to_numpy(np.float64, copy=False)
    eta += re_sig_f * st_re



    # per-row 7-way probs
    tau_full = np.empty(8, dtype=np.float64); tau_full[0] = -np.inf; tau_full[1:7] = taus_np; tau_full[7] = np.inf
    cdf_hi = Phi(tau_full[1:, None] - eta[None, :])  # (7,N)
    cdf_lo = Phi(tau_full[:-1, None] - eta[None, :])
    P = np.clip(cdf_hi - cdf_lo, 1e-12, 1.0)
    P /= P.sum(axis=0, keepdims=True)

    cbg_col = dfb["cbg_id"].astype(str).to_numpy()
    st_col  = dfb["state_postal"].astype(str).to_numpy()

    # accumulate Σ w·p_k and Σw by CBG
    for k in range(7):
        wk = (w * P[k, :])
        for cid, val in zip(cbg_col, wk):
            cbg_sum[cid][k] += float(val)
    for cid, val in zip(cbg_col, w):
        cbg_W[cid] += float(val)
    for cid, sp in zip(cbg_col, st_col):
        if cid not in cbg_state: cbg_state[cid] = sp

# ---------- form CBG dataframe (uncalibrated) ----------
cbg_ids = list(cbg_sum.keys())
sum_mat = np.vstack([cbg_sum[cid] for cid in cbg_ids])           # (M,7)
W_vec   = np.array([cbg_W[cid]   for cid in cbg_ids], dtype=np.float64)
state_vec = np.array([cbg_state[cid] for cid in cbg_ids], dtype=object)

res = pd.DataFrame(sum_mat, columns=[f"sum_p{k}" for k in range(1,8)])
res.insert(0, "cbg_id", cbg_ids)
res["W"] = W_vec
res["state_postal"] = state_vec

# ---------- CBG κ (match local two-party) ----------
try:
    tgt = pd.read_parquet("outputs/mrp/cbg_gop_2p.parquet")[["cbg_id","gop_2p"]]
    res = res.merge(tgt, on="cbg_id", how="left")
    Dsum = res[["sum_p1","sum_p2","sum_p3"]].sum(axis=1).to_numpy()
    Rsum = res[["sum_p5","sum_p6","sum_p7"]].sum(axis=1).to_numpy()
    Bsum = Dsum + Rsum
    mask = res["gop_2p"].notna() & (Bsum > 0)
    if mask.any():
        Rtarget = res.loc[mask,"gop_2p"].to_numpy() * Bsum[mask]
        Dtarget = (1.0 - res.loc[mask,"gop_2p"].to_numpy()) * Bsum[mask]
        r_scale = Rtarget / np.clip(Rsum[mask], 1e-12, None)
        d_scale = Dtarget / np.clip(Dsum[mask], 1e-12, None)
        res.loc[mask, ["sum_p5","sum_p6","sum_p7"]] = res.loc[mask, ["sum_p5","sum_p6","sum_p7"]].mul(r_scale, axis=0)
        res.loc[mask, ["sum_p1","sum_p2","sum_p3"]] = res.loc[mask, ["sum_p1","sum_p2","sum_p3"]].mul(d_scale, axis=0)
        for k in range(1,8):
            res.loc[mask, f"p{k}"] = res.loc[mask, f"sum_p{k}"] / res.loc[mask, "W"]
except Exception as e:
    print("[warn] CBG calibration skipped:", e)

# ---------- State κ (preserve within-state diffs, match state targets) ----------
state_targets = pd.read_parquet("outputs/mrp/state_gop_2p.parquet")[["state_postal","gop_2p"]]
state_targets = dict(zip(state_targets["state_postal"].astype(str), state_targets["gop_2p"]))

for sp, g in res.groupby("state_postal", group_keys=False):
    T = state_targets.get(sp)
    if T is None: continue
    Dtot = g[["sum_p1","sum_p2","sum_p3"]].to_numpy().sum()
    Rtot = g[["sum_p5","sum_p6","sum_p7"]].to_numpy().sum()
    Btot = Dtot + Rtot
    if Btot <= 0: continue
    Rtarget = T * Btot
    Dtarget = (1.0 - T) * Btot
    r_scale = Rtarget / max(Rtot, 1e-12)
    d_scale = Dtarget / max(Dtot, 1e-12)
    idx = g.index
    res.loc[idx, ["sum_p5","sum_p6","sum_p7"]] *= r_scale
    res.loc[idx, ["sum_p1","sum_p2","sum_p3"]] *= d_scale

for k in range(1,8):
    res[f"p{k}"] = res[f"sum_p{k}"] / res["W"].replace(0, np.nan)

# --- ensure row sums = 1 exactly
pcols = [f"p{k}" for k in range(1,8)]
S = res[pcols].sum(axis=1)
mask = S > 0
res.loc[mask, pcols] = res.loc[mask, pcols].div(S[mask], axis=0)
# guard for any zero-weight rows
res.loc[~mask, pcols] = 0.0
res.loc[~mask, "p4"] = 1.0

# ---------- Final CBG output ----------
cbg_out = res[["cbg_id","state_postal","W"] + [f"p{k}" for k in range(1,8)]].copy()
pvals = cbg_out[[f"p{k}" for k in range(1,8)]].to_numpy()
cbg_out["pid7_mean"] = (pvals @ np.arange(1,8)).astype(float)
cbg_out["pid7_mode"] = 1 + np.argmax(pvals, axis=1)

# Optional: attach RUCA or other attrs if available
try:
    ruca = pd.read_parquet("outputs/mrp/cbg_marginals.parquet")[["cbg_id","ruca"]].drop_duplicates("cbg_id")
    cbg_out = cbg_out.merge(ruca, on="cbg_id", how="left")
except Exception:
    pass

# carry state back for convenience
cbg_out = cbg_out.merge(res[["cbg_id","state_postal"]], on="cbg_id", how="left").drop_duplicates("cbg_id")

# -------- Save --------
OUTF = OUTD / "pid7_shares.parquet"
cbg_out.to_parquet(OUTF, index=False)
print(f"✓ PID7 CBG shares saved → {OUTF}")
