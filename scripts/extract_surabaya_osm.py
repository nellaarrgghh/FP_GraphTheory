import os
import time
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import osmnx as ox
import pandas as pd

PLACE_NAME = "Surabaya, East Java, Indonesia"
UTM_CRS = "EPSG:32749"
WGS84_CRS = "EPSG:4326"

OVERPASS_ENDPOINTS = [
    "https://overpass.private.coffee/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass.kumi.systems/api",
    "https://overpass-api.de/api",
]

INDOOR_TAGS = {
    "shop": ["mall", "supermarket", "department_store"],
    "amenity": ["cafe", "library"],
    "highway": ["bus_stop"],
}

GREEN_TAGS = {
    "leisure": ["park", "garden"],
    "landuse": ["forest"],
    "natural": ["wood"],
}

SHADE_TAGS = {
    "natural": ["tree_row"],
}


def run_with_overpass_fallback(fn, *args, **kwargs):
    last_err = None
    for attempt in range(8):
        endpoint = OVERPASS_ENDPOINTS[attempt % len(OVERPASS_ENDPOINTS)]
        ox.settings.overpass_url = endpoint
        ox.settings.overpass_rate_limit = False
        ox.settings.requests_timeout = 180
        try:
            return fn(*args, **kwargs)
        except Exception as err:
            last_err = err
            wait_s = min(5 * (attempt + 1), 20)
            print(f"Overpass error on {endpoint}: {type(err).__name__}. Switching mirror after {wait_s}s...")
            time.sleep(wait_s)
    raise last_err


def resolve_subtype(row, tag_dict):
    for key, allowed_vals in tag_dict.items():
        val = row.get(key)
        if pd.notna(val) and str(val).strip() in allowed_vals:
            return f"{key}={val}"
    return "unknown"


def clean_hubs(gdf, category, tag_dict):
    gdf = gdf.reset_index()
    # Filter strictly to rows matching the requested tag key-value pairs.
    mask = pd.Series(False, index=gdf.index)
    for key, allowed_vals in tag_dict.items():
        if key in gdf.columns:
            mask = mask | gdf[key].astype(str).isin(allowed_vals)
    gdf = gdf[mask].copy()

    # Deduplicate same OSM element id across multiple tag matches.
    if "id" in gdf.columns:
        gdf = gdf.drop_duplicates(subset=["id"]).copy()
    else:
        gdf = gdf.drop_duplicates(subset=["geometry"]).copy()

    # Project to UTM Zone 49S before computing centroids so polygon centers are metrically accurate.
    gdf_utm = gdf.to_crs(UTM_CRS)
    centroids_utm = gdf_utm.geometry.centroid
    centroids_wgs = gpd.GeoSeries(centroids_utm, crs=UTM_CRS).to_crs(WGS84_CRS)

    records = pd.DataFrame({
        "osm_type": gdf["element"] if "element" in gdf.columns else "feature",
        "osm_id": gdf["id"] if "id" in gdf.columns else range(len(gdf)),
        "name": gdf["name"].fillna("Unnamed") if "name" in gdf.columns else "Unnamed",
        "hub_category": category,
        "subtype": gdf.apply(resolve_subtype, tag_dict=tag_dict, axis=1),
        "lat": centroids_wgs.y.values,
        "lon": centroids_wgs.x.values,
    })
    records = records.drop_duplicates(subset=["hub_category", "lat", "lon"]).reset_index(drop=True)
    return gpd.GeoDataFrame(
        records,
        geometry=gpd.points_from_xy(records["lon"], records["lat"]),
        crs=WGS84_CRS,
    )


def main():
    ox.settings.use_cache = True
    ox.settings.log_console = False
    if "tree_lined" not in ox.settings.useful_tags_way:
        ox.settings.useful_tags_way = list(ox.settings.useful_tags_way) + ["tree_lined"]

    print(f"Fetching boundary and features for {PLACE_NAME}...")
    boundary_gdf = ox.geocode_to_gdf(PLACE_NAME).to_crs(WGS84_CRS)
    city_poly = boundary_gdf.geometry.iloc[0]

    raw_indoor = run_with_overpass_fallback(ox.features_from_polygon, city_poly, INDOOR_TAGS)
    raw_green = run_with_overpass_fallback(ox.features_from_polygon, city_poly, GREEN_TAGS)

    try:
        raw_trees = run_with_overpass_fallback(ox.features_from_polygon, city_poly, SHADE_TAGS)
    except Exception:
        raw_trees = gpd.GeoDataFrame(geometry=[], crs=WGS84_CRS)

    indoor_hubs = clean_hubs(raw_indoor, "indoor_cooling_hub", INDOOR_TAGS)
    green_hubs = clean_hubs(raw_green, "green_cooling_hub", GREEN_TAGS)
    all_hubs = pd.concat([indoor_hubs, green_hubs], ignore_index=True)

    print("Fetching walkable street network (network_type='walk')...")
    G_walk = run_with_overpass_fallback(
        ox.graph_from_polygon,
        city_poly,
        network_type="walk",
        simplify=True,
    )
    G_undir = ox.convert.to_undirected(G_walk)
    edges_gdf = ox.graph_to_gdfs(G_undir, nodes=False, edges=True).reset_index()

    # Deduplicate parallel undirected segments between identical endpoints and length.
    edges_gdf["u_min"] = edges_gdf[["u", "v"]].min(axis=1)
    edges_gdf["v_max"] = edges_gdf[["u", "v"]].max(axis=1)
    edges_gdf["len_round"] = edges_gdf["length"].round(2)
    edges_gdf = edges_gdf.drop_duplicates(subset=["u_min", "v_max", "len_round"]).copy()

    # Check explicit tree_lined tag on streets.
    if "tree_lined" in edges_gdf.columns:
        has_tree_tag = edges_gdf["tree_lined"].astype(str).str.lower().isin(["yes", "both", "left", "right", "true"])
    else:
        has_tree_tag = pd.Series(False, index=edges_gdf.index)

    # Spatial proximity check in UTM 49S: streets within 15m of green polygons or mapped tree rows.
    edges_utm = edges_gdf.to_crs(UTM_CRS)
    green_polys_utm = raw_green[raw_green.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].to_crs(UTM_CRS)

    shade_buffers = []
    if not green_polys_utm.empty:
        shade_buffers.append(green_polys_utm.geometry.buffer(15.0))
    if not raw_trees.empty:
        trees_utm = raw_trees.to_crs(UTM_CRS)
        shade_buffers.append(trees_utm.geometry.buffer(10.0))

    if shade_buffers:
        combined_shade_geom = pd.concat(shade_buffers, ignore_index=True).union_all()
        near_green = edges_utm.geometry.intersects(combined_shade_geom)
    else:
        near_green = pd.Series(False, index=edges_gdf.index)

    edges_gdf["is_preshaded"] = has_tree_tag | near_green.values
    edges_gdf["shade_source"] = "unshaded"
    edges_gdf.loc[near_green.values, "shade_source"] = "adjacent_park_or_trees"
    edges_gdf.loc[has_tree_tag, "shade_source"] = "osm_tree_lined_tag"

    hubs_csv_path = "surabaya_hubs.csv"
    edges_csv_path = "surabaya_edges_sample.csv"

    all_hubs.drop(columns=["geometry"]).to_csv(hubs_csv_path, index=False)

    edge_cols = ["u", "v", "osmid", "name", "highway", "length", "is_preshaded", "shade_source"]
    available_edge_cols = [c for c in edge_cols if c in edges_gdf.columns]
    preshaded_df = edges_gdf[edges_gdf["is_preshaded"]][available_edge_cols]
    unshaded_df = edges_gdf[~edges_gdf["is_preshaded"]][available_edge_cols]
    sample_size = min(len(edges_gdf), 10000)
    if len(preshaded_df) < sample_size:
        rem = sample_size - len(preshaded_df)
        edges_sample = pd.concat([preshaded_df, unshaded_df.head(rem)], ignore_index=True)
    else:
        edges_sample = preshaded_df.head(sample_size)
    edges_sample.to_csv(edges_csv_path, index=False)

    total_indoor = len(indoor_hubs)
    total_green = len(green_hubs)
    total_hubs = len(all_hubs)
    total_edges = len(edges_gdf)
    total_nodes = G_undir.number_of_nodes()
    preshaded_count = int(edges_gdf["is_preshaded"].sum())
    preshaded_pct = (preshaded_count / total_edges) * 100 if total_edges else 0.0
    tag_shaded_count = int(has_tree_tag.sum())
    adj_shaded_count = int((near_green.values & ~has_tree_tag).sum())
    mean_len = float(edges_gdf["length"].mean())
    median_len = float(edges_gdf["length"].median())
    total_km = float(edges_gdf["length"].sum() / 1000.0)

    print("\n" + "=" * 72)
    print("SURABAYA SHADE NETWORK (SejukinSBY) - INITIAL OSM GRAPH STATISTICS")
    print("=" * 72)
    summary_rows = [
        ("Indoor Cooling Hubs (Mall, Supermarket, Dept Store, Cafe, Library, Bus Stop)", f"{total_indoor:,}"),
        ("Green Cooling Hubs (Park, Garden, Forest, Wood)", f"{total_green:,}"),
        ("Total Cooling Hubs (Candidate Terminal Nodes)", f"{total_hubs:,}"),
        ("Walkable Network Intersections (Graph Vertices |V|)", f"{total_nodes:,}"),
        ("Walkable Street Segments (Undirected Graph Edges |E|)", f"{total_edges:,}"),
        ("Total Walkable Network Length", f"{total_km:,.2f} km"),
        ("Pre-Shaded Street Segments (Total)", f"{preshaded_count:,} ({preshaded_pct:.2f}%)"),
        ("  - Explicit OSM tag (tree_lined=*)", f"{tag_shaded_count:,}"),
        ("  - Adjacent to Park/Forest/Tree Row (<=15m in EPSG:32749)", f"{adj_shaded_count:,}"),
        ("Mean Street Segment Length", f"{mean_len:.2f} m"),
        ("Median Street Segment Length", f"{median_len:.2f} m"),
    ]
    for metric, val in summary_rows:
        print(f"{metric:<68} : {val:>18}")
    print("=" * 72)

    print("\nBreakdown by Hub Subtype:")
    print(all_hubs.groupby(["hub_category", "subtype"]).size().to_string())

    print("\nRendering high-resolution proposal map (surabaya_proposal_map.png)...")
    fig, ax = plt.subplots(figsize=(14, 11), dpi=300)
    bg_color = "#0F1419"
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    boundary_gdf.plot(
        ax=ax,
        facecolor="#161D24",
        edgecolor="#4A5568",
        linewidth=1.2,
        zorder=1,
    )

    unshaded_edges = edges_gdf[~edges_gdf["is_preshaded"]]
    shaded_edges = edges_gdf[edges_gdf["is_preshaded"]]

    unshaded_edges.plot(
        ax=ax,
        color="#334155",
        linewidth=0.28,
        alpha=0.72,
        zorder=2,
    )

    if not shaded_edges.empty:
        shaded_edges.plot(
            ax=ax,
            color="#34D399",
            linewidth=0.55,
            alpha=0.85,
            zorder=3,
        )

    green_hubs.plot(
        ax=ax,
        color="#2ECC71",
        edgecolor="#0B3B1E",
        linewidth=0.25,
        markersize=14,
        alpha=0.88,
        zorder=4,
    )

    indoor_hubs.plot(
        ax=ax,
        color="#38BDF8",
        edgecolor="#082F49",
        linewidth=0.25,
        markersize=11,
        alpha=0.85,
        zorder=5,
    )

    minx, miny, maxx, maxy = boundary_gdf.total_bounds
    dx = (maxx - minx) * 0.03
    dy = (maxy - miny) * 0.04
    ax.set_xlim(minx - dx, maxx + dx)
    ax.set_ylim(miny - dy, maxy + dy)

    ax.set_title(
        "Surabaya Shade Network (SejukinSBY): Cooling Hubs & Walkable Graph",
        fontsize=16,
        fontweight="bold",
        color="#F8FAFC",
        pad=22,
        loc="left",
    )
    ax.text(
        0.0,
        1.012,
        (
            f"Walkable Graph: {total_edges:,} segments ({total_km:,.0f} km, median {median_len:.1f} m)  |  "
            f"Indoor Hubs: {total_indoor:,}  |  Green Hubs: {total_green:,}  |  "
            f"Pre-Shaded Segments: {preshaded_count:,} ({preshaded_pct:.1f}%)"
        ),
        transform=ax.transAxes,
        fontsize=10.5,
        color="#CBD5E1",
        va="bottom",
        ha="left",
    )

    legend_elements = [
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            label=f"Indoor Cooling Hubs (n = {total_indoor:,})",
            markerfacecolor="#38BDF8",
            markeredgecolor="#082F49",
            markersize=8,
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            label=f"Green Cooling Hubs: Parks & Forests (n = {total_green:,})",
            markerfacecolor="#2ECC71",
            markeredgecolor="#0B3B1E",
            markersize=8.5,
        ),
        Line2D(
            [0], [0],
            color="#34D399",
            lw=1.6,
            label=f"Pre-Shaded Walkable Segments (n = {preshaded_count:,})",
        ),
        Line2D(
            [0], [0],
            color="#475569",
            lw=1.2,
            label=f"Walkable Street Network (n = {total_edges:,} edges)",
        ),
        Patch(
            facecolor="#161D24",
            edgecolor="#4A5568",
            label="Surabaya Municipal Boundary",
        ),
    ]
    legend = ax.legend(
        handles=legend_elements,
        loc="lower left",
        frameon=True,
        facecolor="#161D24",
        edgecolor="#334155",
        fontsize=9.5,
        labelcolor="#F1F5F9",
        borderpad=0.9,
        handletextpad=0.8,
    )
    legend.set_zorder(10)

    scale_km = 5.0
    deg_per_km_lon = 1.0 / 110.43
    bar_lon_len = scale_km * deg_per_km_lon
    bar_x1 = maxx - (maxx - minx) * 0.03
    bar_x0 = bar_x1 - bar_lon_len
    bar_y = maxy - (maxy - miny) * 0.04

    ax.plot([bar_x0, bar_x1], [bar_y, bar_y], color="#E2E8F0", linewidth=2.5, zorder=10)
    ax.plot([bar_x0, bar_x0], [bar_y - 0.002, bar_y + 0.002], color="#E2E8F0", linewidth=1.8, zorder=10)
    ax.plot([bar_x1, bar_x1], [bar_y - 0.002, bar_y + 0.002], color="#E2E8F0", linewidth=1.8, zorder=10)
    ax.text(
        (bar_x0 + bar_x1) / 2.0,
        bar_y + 0.0035,
        "5 km (UTM 49S / EPSG:32749)",
        color="#E2E8F0",
        fontsize=8.5,
        ha="center",
        va="bottom",
        zorder=10,
    )

    ax.tick_params(colors="#94A3B8", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(0.8)
    ax.set_xlabel("Longitude (°E)", color="#94A3B8", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Latitude (°S)", color="#94A3B8", fontsize=9.5, labelpad=6)

    fig.text(
        0.98,
        0.015,
        "Source: OpenStreetMap via OSMnx  |  Centroids computed in UTM Zone 49S (EPSG:32749), displayed in WGS84 (EPSG:4326)",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#94A3B8",
    )

    plt.tight_layout(rect=[0.0, 0.025, 1.0, 0.98])
    output_png = "surabaya_proposal_map.png"
    plt.savefig(output_png, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Map saved to {os.path.abspath(output_png)}")


if __name__ == "__main__":
    main()
