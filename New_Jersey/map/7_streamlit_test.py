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
    "057": "jackson", "059": "jefferson", "061": "kiowa", "063": "kit carson", "065": "lake",
    "067": "la plata", "069": "larimer", "071": "las animas", "073": "lincoln", "075": "logan",
    "077": "mesa", "079": "mineral", "081": "moffat", "083": "montezuma", "085": "montrose",
    "087": "morgan", "089": "otero", "091": "ouray", "093": "park", "095": "phillips", "097": "pitkin",
    "099": "prowers", "101": "pueblo", "103": "rio blanco", "105": "rio grande", "107": "routt",
    "109": "saguache", "111": "san juan", "113": "san miguel", "115": "sedgwick", "117": "summit",
    "119": "teller", "121": "washington", "123": "weld", "125": "yuma"
}

@st.cache_data
def load_data():
    shapes = gpd.read_file("Precinct_to_census_blocks/tl_2020_08_vtd20/tl_2020_08_vtd20.shp")
    shapes["county_fips"] = shapes["COUNTYFP20"].astype(str).str.zfill(3)
    shapes["county_name"] = shapes["county_fips"].map(fips_to_name)
    shapes["precinct_num"] = shapes["VTDST20"].astype(str).str.zfill(6)
    shapes["precinct_code"] = shapes["precinct_num"].str[-3:]
    shapes = shapes[["county_name", "precinct_code", "geometry"]]

    scores = pd.read_csv("output/precinct_candidate_scores_with_confidence_nj.csv")
    scores["precinct_num"] = scores["precinct_num"].astype(str).str.zfill(3)
    scores["county_name"] = scores["county_name"].str.strip().str.lower()
    scores["precinct_code"] = scores["precinct_num"]

    merged = shapes.merge(scores, on=["county_name", "precinct_code"], how="inner")

    turnout = pd.read_stata("socio_demo_politics_precinct_final_nj.dta")
    turnout["precinct_num"] = turnout["precinct_num"].astype(str).str.zfill(3)
    turnout["county_name"] = turnout["county_name"].str.strip().str.lower()
    turnout["precinct_code"] = turnout["precinct_num"]

    merged = merged.merge(
        turnout[["county_name", "precinct_code", "totalvoters", "totalvoterturnout1"]],
        on=["county_name", "precinct_code"],
        how="left"
    )

    return gpd.GeoDataFrame(merged, geometry="geometry", crs=shapes.crs), shapes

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

    gdf_map[["r", "g", "b", "a"]] = pd.DataFrame(gdf_map["rgb"].tolist(), index=gdf_map.index)
    gdf_map = gdf_map.to_crs(epsg=4326)

    geojson = to_geojson_cached(gdf_map, key=f"{value_col}_{gdf_map.shape[0]}")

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
st.title("🗳️ New Jersey Precinct-Level Candidate Score Explorer")

tabs = st.tabs(["🗺️ Maps", "📊 Tables"])

with tabs[0]:
    candidate_list = sorted(gdf["candidate"].dropna().unique())
    cand1 = st.selectbox("Candidate A", ["All"] + candidate_list, index=candidate_list.index("Michael Bennet") + 1)
    cand2 = st.selectbox("Candidate B", ["All"] + candidate_list, index=candidate_list.index("Phil Weiser") + 1)

    filtered = gdf.copy()  # No filtering on confidence

    if cand1 != "All":
        df1 = gdf[gdf["candidate"] == cand1].copy()
        df1["score"] = df1["score"].round(2)
        st.subheader(f"{cand1} — Score Map")
        show_pydeck_map(df1, "score", candidate_name=cand1)

    if cand2 != "All":
        df2 = gdf[gdf["candidate"] == cand2].copy()
        df2["score"] = df2["score"].round(2)
        st.subheader(f"{cand2} — Score Map")
        show_pydeck_map(df2, "score", candidate_name=cand2)

    if cand1 != "All" and cand2 != "All" and cand1 != cand2:
        wide = gdf.pivot(index=["county_name", "precinct_code"], columns="candidate", values="score").reset_index()
        wide = wide.dropna(subset=[cand1, cand2])
        wide["net_score"] = (wide[cand1] - wide[cand2]).round(2)
        wide["cand1_score"] = wide[cand1].round(2)
        wide["cand2_score"] = wide[cand2].round(2)

        geo_net = shapes.merge(wide, on=["county_name", "precinct_code"], how="inner")
        geo_net = gpd.GeoDataFrame(geo_net, geometry="geometry", crs=shapes.crs)

        st.subheader(f"Net Support: {cand1} minus {cand2}")
        show_pydeck_map(geo_net, "net_score", candidate_name=cand1, other_score_col="cand2_score", second_name=cand2)

with tabs[1]:
    gdf["priority"] = (gdf["normalized_score"] * gdf["totalvoters"] * gdf["totalvoterturnout1"]).round(0)
    gdf["score"] = gdf["score"].round(2)
    gdf["normalized_score"] = gdf["normalized_score"].round(2)
    gdf["voter turnout"] = gdf["totalvoterturnout1"].apply(lambda x: f"{int(round(x))}%" if pd.notnull(x) else "N/A")

    st.subheader("📌 Filtered Table")
    table_cand1 = st.selectbox("Filter Candidate A", ["All"] + candidate_list, key="table_cand1", index=candidate_list.index("Michael Bennet") + 1)
    filtered_table = gdf if table_cand1 == "All" else gdf[gdf["candidate"] == table_cand1]

    display_df = filtered_table.rename(columns={"totalvoters": "number of voters"})[[
        "county_name", "precinct_code", "candidate", "score", "normalized_score",
        "number of voters", "voter turnout", "priority"
    ]]
    st.dataframe(display_df.sort_values("priority", ascending=False), use_container_width=True)
    st.download_button("Download Filtered Table", display_df.to_csv(index=False), file_name="target_filtered.csv")

    st.subheader("🆚 Net Table Between Two Candidates")
    cand_x = st.selectbox("Compare A", candidate_list, key="compare_a", index=candidate_list.index("Michael Bennet"))
    cand_y = st.selectbox("Compare B", candidate_list, key="compare_b", index=candidate_list.index("Phil Weiser"))

    if cand_x != cand_y:
        net_df = gdf[gdf["candidate"].isin([cand_x, cand_y])].pivot_table(
            index=["county_name", "precinct_code", "totalvoters", "totalvoterturnout1"],
            columns="candidate",
            values="score"
        ).dropna().reset_index()

        net_df["net_score"] = (net_df[cand_x] - net_df[cand_y]).round(2)
        net_df["number of voters"] = net_df["totalvoters"]
        net_df["voter turnout"] = net_df["totalvoterturnout1"].apply(lambda x: f"{int(round(x))}%" if pd.notnull(x) else "N/A")

        net_display = net_df.rename(columns={
            cand_x: f"{cand_x} Score",
            cand_y: f"{cand_y} Score"
        })[[
            "county_name", "precinct_code", f"{cand_x} Score", f"{cand_y} Score",
            "net_score", "number of voters", "voter turnout"
        ]]

        st.dataframe(net_display.sort_values("net_score", ascending=False), use_container_width=True)
        st.download_button("Download Net Table", net_display.to_csv(index=False), file_name="net_scores.csv")
    else:
        st.info("Please select two different candidates for comparison.")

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
