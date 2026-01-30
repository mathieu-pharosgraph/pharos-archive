import geopandas as gpd

# === Load the shapefile ===
gdf = gpd.read_file("/Users/mathieutrepanier/Downloads/nj_2020_vtd_estimates/nj_2020_vtd_estimates.shp")  # update path as needed

# === Preview basic structure ===
print("Columns:", gdf.columns.tolist())
print("\nSample rows:")
print(gdf.head())

# === Optional: Check coordinate system and geometry info ===
print("\nCRS:", gdf.crs)
print("\nGeometry type:", gdf.geom_type.unique())

# === Optional: Unique values in key fields ===
if 'COUNTYFP20' in gdf.columns:
    print("\nUnique county codes:", gdf['COUNTYFP20'].unique())

if 'VTDST20' in gdf.columns:
    print("\nSample precinct codes:", gdf['VTDST20'].unique()[:10])

# === Optional: Save a GeoJSON sample for preview in a map viewer ===
gdf.head(50).to_file("nj_sample.geojson", driver="GeoJSON")
