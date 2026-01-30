import geopandas as gpd
import pandas as pd

# Load shapefile (Census VTDs)
vtd_path = "Precinct_to_census_blocks/tl_2020_08_vtd20/tl_2020_08_vtd20.shp"
gdf = gpd.read_file(vtd_path)

county_df = pd.DataFrame({
    "county_name": [
        "adams", "alamosa", "arapahoe", "archuleta", "baca", "bent", "boulder", "broomfield",
        "chaffee", "cheyenne", "clear creek", "conejos", "costilla", "crowley", "custer",
        "delta", "denver", "dolores", "douglas", "eagle", "el paso", "elbert", "fremont",
        "garfield", "gilpin", "grand", "gunnison", "hinsdale", "huerfano", "kiowa", "kit carson",
        "la plata", "larimer", "las animas", "mesa", "mineral", "moffat", "montezuma",
        "montrose", "otero", "ouray", "park", "pitkin", "prowers", "pueblo", "rio blanco",
        "rio grande", "routt", "saguache", "san juan", "san miguel", "sedgwick", "summit",
        "teller", "weld"
    ],
    "fips": [
        8001, 8003, 8005, 8007, 8009, 8011, 8013, 8014, 8015, 8017, 8019, 8021, 8023, 8025, 8027,
        8029, 8031, 8033, 8035, 8037, 8041, 8039, 8043, 8045, 8047, 8049, 8051, 8053, 8055, 8061,
        8063, 8067, 8069, 8071, 8077, 8079, 8081, 8083, 8085, 8089, 8091, 8093, 8097, 8099, 8101,
        8103, 8105, 8107, 8109, 8111, 8113, 8115, 8117, 8119, 8123
    ]
})

# Convert 5-digit FIPS to 3-digit strings
county_df["fips3"] = county_df["fips"].astype(str).str[-3:]

# Build the mapping
fips_to_county = dict(zip(county_df["fips3"], county_df["county_name"]))

gdf["county_name"] = gdf["COUNTYFP20"].map(fips_to_county)

# Ensure precinct code is padded
gdf["precinct_num"] = gdf["VTDST20"].str.zfill(3)

# Load candidate scores
scores = pd.read_csv("output/precinct_candidate_scores_with_confidence.csv")

gdf["precinct_num"] = gdf["VTDST20"].astype(str).str.zfill(3)
scores["precinct_num"] = scores["precinct_num"].astype(str).str.zfill(3)

gdf["county_name"] = gdf["county_name"].str.strip().str.lower()
scores["county_name"] = scores["county_name"].str.strip().str.lower()

print(gdf[["precinct_num", "county_name"]].dtypes)
print(scores[["precinct_num", "county_name"]].dtypes)

# Merge shapefile with scores
geo = gdf.merge(scores, on=["county_name", "precinct_num"], how="right")

# Optional: load turnout data
turnout = pd.read_stata("socio_demo_politics_precinct_final.dta")
turnout["precinct_num"] = turnout["precinct_num"].astype(str).str.zfill(3)
turnout["county_name"] = turnout["county_name"].str.lower().str.strip()

# Merge in voter turnout
geo = geo.merge(
    turnout[["county_name", "precinct_num", "totalvoters", "totalvoterturnout1"]],
    on=["county_name", "precinct_num"], how="left"
)


# Compute priority metric
geo["priority_score"] = geo["normalized_score"] * geo["totalvoterturnout1"] * geo["totalvoters"]

# Save to GeoPackage or GeoJSON
geo.to_file("output/precinct_scores_with_geometry.gpkg", layer="precinct_scores", driver="GPKG")
