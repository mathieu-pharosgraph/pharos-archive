import geopandas as gpd
import pandas as pd

# --- Load Census blocks ---
blocks = gpd.read_file("Precinct_to_census_blocks/tl_2020_34_tabblock20/tl_2020_34_tabblock20.shp")

# --- Load municipality boundaries from TIGER/Line Places shapefile (NJ only) ---
# You can download: tl_2020_34_place.zip from Census
municipalities = gpd.read_file("Precinct_to_census_blocks/tl_2020_34_place/tl_2020_34_place.shp")

# --- Match CRS ---
blocks = blocks.to_crs(municipalities.crs)

# --- Spatial join: assign each block to a municipality based on geometry ---
joined = gpd.sjoin(
    blocks[['GEOID20', 'geometry']],
    municipalities[['NAME', 'geometry']],
    how="left",
    predicate="intersects"
)

# --- Clean & normalize ---
joined['municipality_clean'] = (
    joined['NAME']
    .str.lower()
    .str.replace(r'\btownship\b|\bborough\b|\bcity\b|\btown\b', '', regex=True)
    .str.strip()
)

# --- Output: block → municipality mapping ---
result = joined[['GEOID20', 'municipality_clean']].drop_duplicates()
# Remove duplicates and drop geometry just in case
result = result[['GEOID20', 'municipality_clean']].drop_duplicates()

# Ensure all fields are strings and no nulls
result = result.dropna().astype(str)

# Save with explicit encoding
result.to_csv("block_to_municipality_mapping_nj.csv", index=False, encoding='utf-8')

print("✅ Clean CSV saved: block_to_municipality_mapping_nj.csv")
print(f"✅ Rows: {result.shape[0]}, Municipalities: {result['municipality_clean'].nunique()}")


print("✅ Saved: block_to_municipality_mapping_nj.csv")
print(f"✅ Unique municipalities found: {result['municipality_clean'].nunique()}")
print(f"✅ Total blocks mapped: {result.shape[0]}")
