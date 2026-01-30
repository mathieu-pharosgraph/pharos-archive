import pandas as pd

# --- Load the MIT precinct-level voting file ---
df = pd.read_csv("outputs/nj_precinct_dem_turnout_merged.csv")

# --- Clean municipality name ---
# Ensure consistent formatting
df['municipality_clean'] = df['normalized_muni'].str.lower().str.strip()

# Optional: also keep county info if useful
df['county_clean'] = df['county_name'].str.lower().str.strip()

# --- Aggregate to municipality level ---
muni_votes = df.groupby(['county_clean', 'municipality_clean']).agg({
    'dem_share': 'mean',         # or weighted mean if vote counts available
    'turnout': 'mean',
    'totalvoters': 'mean'
}).reset_index()

# Optional: round for clarity
muni_votes['turnout'] = muni_votes['turnout'].round(1)
muni_votes['totalvoters'] = muni_votes['totalvoters'].round(0).astype('Int64')
muni_votes['dem_share'] = muni_votes['dem_share'].round(4)

# --- Save the municipality-level voting file ---
muni_votes.to_csv("outputs/nj_municipality_voting.csv", index=False)
print("✅ Saved: outputs/nj_municipality_voting.csv")
print(f"✅ Municipalities covered: {muni_votes.shape[0]}")
