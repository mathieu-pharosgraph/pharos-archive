import geopandas as gpd

# Load files
blocks = gpd.read_file("Precinct_to_census_blocks/tl_2020_08_tabblock20/tl_2020_08_tabblock20.shp")
vtds = gpd.read_file("Precinct_to_census_blocks/tl_2020_08_vtd20/tl_2020_08_vtd20.shp")
print(vtds.columns)

# Match CRS
blocks = blocks.to_crs(vtds.crs)

# Spatial join (no suffixes needed here)
joined = gpd.sjoin(
    blocks,
    vtds[['VTDST20', 'NAME20', 'geometry']],
    how="left",
    predicate="intersects"
)

# Confirm columns after join
print(joined.columns.tolist())  # DEBUG

# Extract clean mapping
result = joined[['GEOID20', 'VTDST20', 'NAME20_right']]
result = result.rename(columns={'NAME20_right': 'PrecinctName'})
result.to_csv("block_to_precinct_mapping.csv", index=False)

