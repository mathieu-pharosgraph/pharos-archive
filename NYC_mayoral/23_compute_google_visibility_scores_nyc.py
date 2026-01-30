import pandas as pd
from pathlib import Path
import numpy as np

# === Config ===
INPUT_PATH = "data/raw_google_trends_nyc.csv"  # Replace with your actual file
OUTPUT_PATH = "outputs/candidate_google_trends_nyc.csv"
ROLLING_WINDOW = 7

# === Step 1: Load & Clean Header ===
with open(INPUT_PATH, "r") as f:
    lines = f.readlines()

# Find the actual header line (first line with "Day")
for i, line in enumerate(lines):
    if line.lower().startswith("day") or line.lower().startswith(" date"):
        header_index = i
        break
else:
    raise ValueError("❌ Could not find header line starting with 'Day'.")

# Load the data starting from the actual header line
df = pd.read_csv(INPUT_PATH, skiprows=header_index)

# Clean column names (remove trailing Google Trends tags)
df.columns = [col.split(":")[0].strip().lower() for col in df.columns]
df = df.rename(columns={"day": "date"})

# === Step 2: Replace "<1" with 1 and cast to integers ===
for col in df.columns:
    if col != "date":
        df[col] = df[col].astype(str).str.replace("<1", "1", regex=False)
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

# === Step 3: Compute rolling average ===
df_rolling = df.set_index("date").rolling(window=ROLLING_WINDOW, min_periods=1).mean()

# Slice to most recent 30-day window
recent = df_rolling.loc["4/17/25":"7/16/25"]  # or compute programmatically from latest date

# === Step 4: Slice to full 90-day window
sustained = df_rolling.mean()
peak = df_rolling.max()

# === Step 5: Log-scale both
log_sustained = np.log1p(sustained)
log_peak = np.log1p(peak)

# === Step 6: Normalize both to 0–1
sustained_scaled = (log_sustained - log_sustained.min()) / (log_sustained.max() - log_sustained.min() + 1e-6)
peak_scaled = (log_peak - log_peak.min()) / (log_peak.max() - log_peak.min() + 1e-6)

# === Step 7: Hybrid visibility score (50% sustained + 50% peak)
visibility = 0.8 * sustained_scaled + 0.2 * peak_scaled


# === Step 8: Output
out_df = pd.DataFrame({
    "candidate": visibility.index.str.strip().str.lower(),
    "visibility_score": visibility.values
})


# === Save
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
out_df.to_csv(OUTPUT_PATH, index=False)
print(f"✅ Saved visibility scores to {OUTPUT_PATH}")
print(out_df)
