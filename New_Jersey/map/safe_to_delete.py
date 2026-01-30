import streamlit as st
import geopandas as gpd
import pandas as pd
import pydeck as pdk
import json
from hashlib import md5

st.set_page_config(layout="wide")

fips_to_name = {
    "001": "adams", "003": "alamosa", "005": "arapahoe", "007": "archuleta", "009": "baca", "011": "bent",
    "013": "boulder", "014": "broomfield", "015": "chaffee", "017": "cheyenne", "019": "clear creek",
    "021": "conejos", "023": "costilla", "025": "crowley", "027": "custer", "029": "delta", "031": "denver",
    "033": "dolores", "035": "douglas", "037": "eagle", "039": "elbert", "041": "el paso", "043": "fremont",
    "045": "garfield", "047": "gilpin", "049": "grand", "051": "gunnison", "053": "hinsdale", "055": "huerfano",
    "061": "kiowa", "063": "kit carson", "067": "la plata", "069": "larimer", "071": "las animas",
    "077": "mesa", "079": "mineral", "081": "moffat", "083": "montezuma", "085": "montrose",
    "089": "otero", "091": "ouray", "093": "park", "097": "pitkin", "099": "prowers", "101": "pueblo",
    "103": "rio blanco", "105": "rio grande", "107": "routt", "109": "saguache", "111": "san juan",
    "113": "san miguel", "115": "sedgwick", "117": "summit", "119": "teller", "123": "weld", "057": "jackson", "059": "jefferson", "061": "kiowa",
    "065": "lake", "073": "lincoln", "075": "logan",
    "087": "morgan", "095": "phillips", "121": "washington",
    "125": "yuma"
}

@st.cache_data
def load_data():
    shapes = gpd.read_file("Precinct_to_census_blocks/tl_2020_08_vtd20/tl_2020_08_vtd20.shp")
    shapes["county_fips"] = shapes["COUNTYFP20"].astype(str).str.zfill(3)
    shapes["county_name"] = shapes["county_fips"].map(fips_to_name)

    # Add debug check right here:
    st.write("Null county_name rows:", shapes[shapes["county_name"].isna()].drop(columns="geometry").head())

    shapes["precinct_num"] = shapes["VTDST20"].astype(str).str.zfill(6)
    shapes["precinct_code"] = shapes["precinct_num"].str[-3:]
    shapes = shapes[["county_name", "precinct_code", "geometry"]]  # ✅ Do this last


    scores = pd.read_csv("output/precinct_candidate_scores_with_confidence.csv")
    scores["precinct_num"] = scores["precinct_num"].astype(str).str.zfill(3)
    scores["county_name"] = scores["county_name"].str.strip().str.lower()
    scores["precinct_code"] = scores["precinct_num"]

    merged = shapes.merge(scores, on=["county_name", "precinct_code"], how="inner")

    turnout = pd.read_stata("socio_demo_politics_precinct_final.dta")
    turnout["precinct_num"] = turnout["precinct_num"].astype(str).str.zfill(3)
    turnout["county_name"] = turnout["county_name"].str.strip().str.lower()
    turnout["precinct_code"] = turnout["precinct_num"]

    merged = merged.merge(
        turnout[["county_name", "precinct_code", "totalvoters", "totalvoterturnout1"]],
        on=["county_name", "precinct_code"],
        how="left"
    )

    return gpd.GeoDataFrame(merged, geometry="geometry", crs=shapes.crs), shapes

def get_missing_precincts(shapes, gdf):
    shape_keys = set(zip(shapes["county_name"], shapes["precinct_code"]))
    data_keys = set(zip(gdf["county_name"], gdf["precinct_code"]))
    return sorted(shape_keys - data_keys)

def name_to_rgb(name):
    h = md5(name.encode()).hexdigest()
    return [int(h[:2], 16), int(h[2:4], 16), int(h[4:6], 16), 200]

@st.cache_data
def to_geojson_cached(_df, key: str):
    return json.loads(_df.to_json())


def show_pydeck_map(gdf_map, value_col, candidate_name=None, other_score_col=None, second_name=None):


    if gdf_map.empty:
        st.info("No data to show on map.")
        return

    gdf_map = gdf_map.copy()
    gdf_map[value_col] = gdf_map[value_col].round(2)

    if "rgb" not in gdf_map.columns:
        gdf_map["score_norm"] = (gdf_map[value_col] - gdf_map[value_col].min()) / (gdf_map[value_col].max() - gdf_map[value_col].min())
        gdf_map["rgb"] = gdf_map["score_norm"].apply(lambda x: [int(255 * (1 - x)), int(255 * x), 50, 200])

    gdf_map["r"] = gdf_map["rgb"].apply(lambda x: x[0])
    gdf_map["g"] = gdf_map["rgb"].apply(lambda x: x[1])
    gdf_map["b"] = gdf_map["rgb"].apply(lambda x: x[2])
    gdf_map["a"] = gdf_map["rgb"].apply(lambda x: x[3])
    gdf_map = gdf_map.to_crs(epsg=4326)

    geojson = to_geojson_cached(gdf_map, key=f"{value_col}_{gdf_map.shape[0]}")
    
    # Tooltip logic
    if value_col == "net_score" and candidate_name and second_name:
        tooltip_fields = f"""
            <b>{candidate_name}:</b> {{cand1_score}}<br>
            <b>{second_name}:</b> {{cand2_score}}<br>
            <b>Net Score:</b> {{net_score}}<br>
            <b>County:</b> {{county_name}}<br>
            <b>Precinct:</b> {{precinct_code}}
        """
    else:
        tooltip_fields = f"""
            <b>Candidate:</b> {candidate_name if candidate_name else 'N/A'}<br>
            <b>County:</b> {{county_name}}<br>
            <b>Precinct:</b> {{precinct_code}}<br>
            <b>{value_col.title()}:</b> {{{value_col}}}
        """

    view_state = pdk.ViewState(latitude=39.0, longitude=-105.5, zoom=7.5)
    layer = pdk.Layer(
        "GeoJsonLayer",
        data=geojson,
        get_fill_color="[properties.r, properties.g, properties.b, properties.a]",
        get_line_color=[0, 0, 0, 160],
        pickable=True,
        auto_highlight=True,
    )

    st.pydeck_chart(pdk.Deck(
        map_style="mapbox://styles/mapbox/light-v9",
        initial_view_state=view_state,
        layers=[layer],
        tooltip={"html": tooltip_fields, "style": {"backgroundColor": "black", "color": "white"}}
    ))

# === App ===
gdf, shapes = load_data()
st.title("🗳️ Colorado Precinct-Level Candidate Score Explorer")

missing = get_missing_precincts(shapes, gdf)
st.markdown(f"🕳️ Missing precincts: {len(missing)}")
if st.checkbox("Show missing precinct list"):
    st.write(pd.DataFrame(missing, columns=["county_name", "precinct_code"]).head(20))

tabs = st.tabs(["🗺️ Maps", "📊 Tables"])

with tabs[0]:
    candidate_list = sorted(gdf["candidate"].dropna().unique())
    cand1 = st.selectbox("Candidate A", ["All"] + candidate_list, key="cand1")
    cand2 = st.selectbox("Candidate B", ["All"] + candidate_list, key="cand2")
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.8)

    filtered = gdf[gdf["confidence"] >= min_conf].copy()

    if cand1 != "All":
        df1 = gpd.GeoDataFrame(filtered[filtered["candidate"] == cand1], geometry="geometry", crs=gdf.crs)
        st.subheader(f"{cand1} — Score Map")
        show_pydeck_map(df1, "score", candidate_name=cand1)

    if cand2 != "All":
        df2 = gpd.GeoDataFrame(filtered[filtered["candidate"] == cand2], geometry="geometry", crs=gdf.crs)
        st.subheader(f"{cand2} — Score Map")
        show_pydeck_map(df2, "score", candidate_name=cand2)

    if cand1 != "All" and cand2 != "All" and cand1 != cand2:
        wide = filtered.pivot(index=["county_name", "precinct_code"], columns="candidate", values="score").reset_index()
        wide = wide.dropna(subset=[cand1, cand2])
        wide["net_score"] = (wide[cand1] - wide[cand2]).round(2)

        geo_net = shapes.merge(wide, on=["county_name", "precinct_code"], how="inner")
        geo_net = gpd.GeoDataFrame(geo_net, geometry="geometry", crs=shapes.crs).to_crs(epsg=4326)
        geo_net["cand1_score"] = geo_net[cand1].round(2)
        geo_net["cand2_score"] = geo_net[cand2].round(2)

        st.subheader(f"Net Support: {cand1} minus {cand2}")
        show_pydeck_map(
            geo_net, "net_score",
            candidate_name=cand1,          # 🟢 this will label cand1_score
            other_score_col="cand2_score",
            second_name=cand2
        )

    st.subheader("🏆 Winner Map (Top Score)")
    winner_wide = gdf.pivot_table(index=["county_name", "precinct_code"], columns="candidate", values="score")
    winner_wide["winner"] = winner_wide.idxmax(axis=1)
    score_cols = [col for col in winner_wide.columns if col != "winner"]
    winner_wide["max_score"] = winner_wide[score_cols].max(axis=1).round(2)
    winner_geo = shapes.merge(winner_wide.reset_index(), on=["county_name", "precinct_code"], how="inner")
    winner_geo["rgb"] = winner_geo["winner"].apply(name_to_rgb)
    winner_geo[["r", "g", "b", "a"]] = pd.DataFrame(winner_geo["rgb"].tolist(), index=winner_geo.index)
    show_pydeck_map(winner_geo, "max_score", candidate_name="Winner")

    st.markdown("### 🎨 Winner Legend")
    for cand in sorted(winner_geo["winner"].unique()):
        rgb = name_to_rgb(cand)
        color_hex = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
        st.markdown(f"<div style='display:flex;align-items:center;gap:8px;'>"
                    f"<div style='width:20px;height:20px;background-color:{color_hex};border-radius:3px;'></div>"
                    f"{cand.title()}</div>", unsafe_allow_html=True)

with tabs[1]:
    gdf["priority"] = (gdf["normalized_score"] * gdf["totalvoters"] * gdf["totalvoterturnout1"]).round(0)

    st.subheader("📌 Filtered Table")
    table_cand1 = st.selectbox("Filter Candidate A", ["All"] + candidate_list, key="table_cand1")
    filtered_table = gdf if table_cand1 == "All" else gdf[gdf["candidate"] == table_cand1]

    display_df = filtered_table.rename(columns={
        "totalvoters": "number of voters",
        "totalvoterturnout1": "voter turnout"
    })[[
        "county_name", "precinct_code", "candidate", "score", "normalized_score",
        "number of voters", "voter turnout", "priority"
    ]]
    st.dataframe(display_df.sort_values("priority", ascending=False), use_container_width=True)
    st.download_button("Download Filtered Table", display_df.to_csv(index=False), file_name="target_filtered.csv")

    st.subheader("🆚 Net Table Between Two Candidates")
    cand_x = st.selectbox("Compare A", candidate_list, key="compare_a")
    cand_y = st.selectbox("Compare B", candidate_list, key="compare_b")

    net_df = gdf[gdf["candidate"].isin([cand_x, cand_y])].pivot_table(
        index=["county_name", "precinct_code"],
        columns="candidate",
        values="score"
    ).dropna()
    net_df["net_score"] = (net_df[cand_x] - net_df[cand_y]).round(2)
    net_df = net_df.reset_index()

    st.dataframe(net_df.sort_values("net_score", ascending=False), use_container_width=True)
    st.download_button("Download Net Table", net_df.to_csv(index=False), file_name="net_scores.csv")

# === Font Styling ===
st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
    font-size: 16px !important;
}
table td, table th {
    font-size: 16px !important;
}
</style>
""", unsafe_allow_html=True)
