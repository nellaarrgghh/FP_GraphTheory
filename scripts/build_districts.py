"""Spatial-join ITS UHI/HVI GeoJSONs to Surabaya OSM data and export 3 playable districts."""

import json
import os
import sys

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, box

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.mst_engine import kruskal_mst

HUBS_CSV = os.path.join(ROOT_DIR, "data", "processed", "surabaya_hubs.csv")
EDGES_GPKG = os.path.join(ROOT_DIR, "data", "processed", "surabaya_walk_edges.gpkg")
EDGES_SAMPLE_CSV = os.path.join(ROOT_DIR, "data", "processed", "surabaya_edges_sample.csv")
UHI_ZONES_GEOJSON = os.path.join(ROOT_DIR, "data", "raw", "uhi_zones_2025_fig2.geojson")
UHI_ANOMALY_GEOJSON = os.path.join(ROOT_DIR, "data", "raw", "uhi_anomaly_zones_2025_fig4.geojson")
HVI_GEOJSON = os.path.join(ROOT_DIR, "data", "raw", "hvi_surabaya_2025.geojson")
DISTRICTS_OUT_DIR = os.path.join(ROOT_DIR, "data", "districts")

UTM_CRS = "EPSG:32749"
WGS84_CRS = "EPSG:4326"

THERMAL_MULTIPLIER = {
    "very_hot": 1.8,
    "hot": 1.5,
    "moderate": 1.25,
    "cool": 1.0,
}

# Curated Surabaya districts with bounding boxes [lat_min, lat_max, lon_min, lon_max].
DISTRICT_SPECS = [
    {
        "district_id": "its_biologi",
        "name": "Kampus ITS - Dept. Biologi",
        "bbox": (-7.2915, -7.2745, 112.7885, 112.8045),
        "center": [-7.2830, 112.7965],
        "max_indoor": 9,
        "max_green": 6,
        "num_candidates": 3,
        "min_spacing_m": 170.0,
    },
    {
        "district_id": "tunjungan_genteng",
        "name": "Tunjungan - Genteng CBD",
        "bbox": (-7.2695, -7.2565, 112.7345, 112.7475),
        "center": [-7.2630, 112.7410],
        "max_indoor": 10,
        "max_green": 6,
        "num_candidates": 3,
        "min_spacing_m": 150.0,
    },
    {
        "district_id": "darmo_bungkul",
        "name": "Darmo - Taman Bungkul",
        "bbox": (-7.2965, -7.2830, 112.7330, 112.7470),
        "center": [-7.2898, 112.7400],
        "max_indoor": 10,
        "max_green": 6,
        "num_candidates": 3,
        "min_spacing_m": 160.0,
    },
]

SUBTYPE_PRIORITY = {
    "leisure=park": 0,
    "landuse=forest": 0,
    "natural=wood": 1,
    "leisure=garden": 1,
    "shop=mall": 0,
    "amenity=library": 0,
    "shop=supermarket": 1,
    "shop=department_store": 1,
    "highway=bus_stop": 2,
    "amenity=cafe": 3,
}


def load_preshaded_keys():
    sample = pd.read_csv(EDGES_SAMPLE_CSV)
    shaded = sample.loc[sample["is_preshaded"], ["u", "v", "length"]]
    return set(
        zip(
            shaded[["u", "v"]].min(axis=1),
            shaded[["u", "v"]].max(axis=1),
            shaded["length"].round(2),
        )
    )


def classify_heat_zone(point_wgs, hot_anom_union, cold_anom_union, uhi_core_union, hvi_gdf):
    if hot_anom_union is not None and hot_anom_union.contains(point_wgs):
        return "very_hot"
    if cold_anom_union is not None and cold_anom_union.contains(point_wgs):
        return "cool"
    if uhi_core_union is not None and uhi_core_union.contains(point_wgs):
        return "hot"

    hits = hvi_gdf[hvi_gdf.geometry.contains(point_wgs)]
    if not hits.empty:
        row = hits.iloc[0]
        kelas = str(row.get("kelas", "")).upper()
        built = float(row.get("built", 0.5) or 0.5)
        if kelas in ("AWAS", "SIAGA") or built >= 0.55:
            return "hot"
        if kelas == "WASPADA" or built >= 0.30:
            return "moderate"
    return "cool"


def select_spaced_hubs(df_utm, limit, min_spacing_m, existing_coords=None):
    selected = []
    coords = list(existing_coords or [])

    # Prefer named landmarks and higher-priority hub subtypes before unnamed stops.
    df_sorted = df_utm.copy()
    df_sorted["_named"] = (df_sorted["name"].fillna("Unnamed") != "Unnamed").astype(int)
    df_sorted["_prio"] = df_sorted["subtype"].map(lambda s: SUBTYPE_PRIORITY.get(s, 4))
    df_sorted = df_sorted.sort_values(by=["_named", "_prio", "name"], ascending=[False, True, True])

    for _, row in df_sorted.iterrows():
        if len(selected) >= limit:
            break
        pt = row.geometry
        if all(pt.distance(c) >= min_spacing_m for c in coords):
            selected.append(row)
            coords.append(pt)
    return selected, coords


def extract_path_coords(graph, node_path):
    coords = []
    preshaded_len = 0.0
    total_len = 0.0

    for u, v in zip(node_path[:-1], node_path[1:]):
        edata = graph[u][v]
        seg_len = float(edata["length"])
        total_len += seg_len
        if edata["is_preshaded"]:
            preshaded_len += seg_len

        geom = edata["geometry"]
        seg_pts = list(geom.coords)
        # Orient LineString from u -> v using endpoint proximity.
        u_xy = graph.nodes[u]["xy"]
        if Point(seg_pts[0]).distance(Point(u_xy)) > Point(seg_pts[-1]).distance(Point(u_xy)):
            seg_pts.reverse()

        if coords:
            seg_pts = seg_pts[1:]
        coords.extend(seg_pts)

    if len(coords) > 2:
        line = LineString(coords).simplify(0.00003, preserve_topology=False)
        coords = list(line.coords)

    latlon = [[round(lat, 6), round(lon, 6)] for lon, lat in coords]
    is_preshaded = total_len > 0 and (preshaded_len / total_len) >= 0.25
    return latlon, total_len, is_preshaded


def build_district(spec, hubs_gdf, edges_gdf, shaded_keys, thermal_layers):
    hot_anom_union, cold_anom_union, uhi_core_union, hvi_gdf = thermal_layers
    lat_min, lat_max, lon_min, lon_max = spec["bbox"]
    pad = 0.003
    clip_box = box(lon_min - pad, lat_min - pad, lon_max + pad, lat_max + pad)

    sub_edges = edges_gdf[edges_gdf.geometry.intersects(clip_box)].copy()
    G = nx.Graph()
    node_xy = {}

    for _, row in sub_edges.iterrows():
        u = int(row["u_min"])
        v = int(row["v_max"])
        length = float(row["length"])
        geom = row.geometry
        key = (u, v, round(length, 2))
        is_shaded = key in shaded_keys

        c0, c1 = geom.coords[0], geom.coords[-1]
        if u not in node_xy:
            node_xy[u] = c0
        if v not in node_xy:
            node_xy[v] = c1

        if G.has_edge(u, v) and G[u][v]["length"] <= length:
            continue
        G.add_edge(u, v, length=length, geometry=geom, is_preshaded=is_shaded)

    for nid, xy in node_xy.items():
        if nid in G:
            G.nodes[nid]["xy"] = xy

    # Keep largest connected component so every hub in the district is mutually reachable.
    largest_cc = max(nx.connected_components(G), key=len)
    G = G.subgraph(largest_cc).copy()

    graph_nodes_ids = list(G.nodes)
    graph_pts_wgs = gpd.GeoSeries(
        [Point(G.nodes[n]["xy"]) for n in graph_nodes_ids], crs=WGS84_CRS
    )
    graph_pts_utm = graph_pts_wgs.to_crs(UTM_CRS)
    gx = np.array([p.x for p in graph_pts_utm])
    gy = np.array([p.y for p in graph_pts_utm])

    def snap_to_street(pt_utm):
        dists = (gx - pt_utm.x) ** 2 + (gy - pt_utm.y) ** 2
        idx = int(np.argmin(dists))
        return graph_nodes_ids[idx], float(np.sqrt(dists[idx]))

    in_box = hubs_gdf[
        hubs_gdf["lat"].between(lat_min, lat_max) & hubs_gdf["lon"].between(lon_min, lon_max)
    ].to_crs(UTM_CRS)

    green_rows, placed_utm = select_spaced_hubs(
        in_box[in_box["hub_category"] == "green_cooling_hub"],
        spec["max_green"],
        spec["min_spacing_m"],
    )
    indoor_rows, placed_utm = select_spaced_hubs(
        in_box[in_box["hub_category"] == "indoor_cooling_hub"],
        spec["max_indoor"],
        spec["min_spacing_m"],
        existing_coords=placed_utm,
    )

    district_nodes = []
    used_street_nodes = set()
    idx_counter = 1

    for row, ntype in [(r, "green_hub") for r in green_rows] + [
        (r, "indoor_hub") for r in indoor_rows
    ]:
        snapped_id, snap_dist = snap_to_street(row.geometry)
        if snapped_id in used_street_nodes or snap_dist > 250.0:
            continue
        used_street_nodes.add(snapped_id)
        name = str(row["name"]).strip()
        if not name or name == "Unnamed":
            label = str(row["subtype"]).split("=")[-1].replace("_", " ").title()
            name = f"{label} {idx_counter}"
        district_nodes.append(
            {
                "id": f"N{idx_counter}",
                "name": name,
                "type": ntype,
                "subtype": str(row["subtype"]),
                "lat": round(float(row["lat"]), 6),
                "lon": round(float(row["lon"]), 6),
                "build_cost": 0.0,
                "_street_node": snapped_id,
                "_utm": row.geometry,
            }
        )
        idx_counter += 1

    # Place optional candidate pocket parks at hot/very_hot unshaded intersections.
    cand_pool = []
    for n_id, pt_wgs, pt_utm in zip(graph_nodes_ids, graph_pts_wgs, graph_pts_utm):
        if n_id in used_street_nodes or G.degree(n_id) < 3:
            continue
        if not (lat_min + 0.002 <= pt_wgs.y <= lat_max - 0.002 and lon_min + 0.002 <= pt_wgs.x <= lon_max - 0.002):
            continue
        hz = classify_heat_zone(pt_wgs, hot_anom_union, cold_anom_union, uhi_core_union, hvi_gdf)
        if hz not in ("very_hot", "hot"):
            continue
        min_d = min(pt_utm.distance(dn["_utm"]) for dn in district_nodes)
        if 140.0 <= min_d <= 450.0:
            prio = 0 if hz == "very_hot" else 1
            cand_pool.append((prio, -G.degree(n_id), min_d, n_id, pt_wgs, pt_utm, hz))

    cand_pool.sort(key=lambda x: (x[0], x[1], x[2]))
    cand_placed = []
    c_idx = 1
    for _, _, _, n_id, pt_wgs, pt_utm, hz in cand_pool:
        if len(cand_placed) >= spec["num_candidates"]:
            break
        if any(pt_utm.distance(cp) < 250.0 for cp in cand_placed):
            continue
        used_street_nodes.add(n_id)
        cand_placed.append(pt_utm)
        district_nodes.append(
            {
                "id": f"C{c_idx}",
                "name": f"Candidate Pocket Park {c_idx}",
                "type": "candidate_park",
                "subtype": f"candidate_{hz}",
                "lat": round(float(pt_wgs.y), 6),
                "lon": round(float(pt_wgs.x), 6),
                "build_cost": 120.0,
                "_street_node": n_id,
                "_utm": pt_utm,
            }
        )
        c_idx += 1

    # Compute pairwise walkable shortest paths and keep a sparse, realistic k-NN corridor graph.
    street_to_id = {n["_street_node"]: n["id"] for n in district_nodes}
    all_street_ids = list(street_to_id.keys())
    pair_paths = {}

    for i, s_u in enumerate(all_street_ids):
        lengths, paths = nx.single_source_dijkstra(G, s_u, weight="length")
        for s_v in all_street_ids[i + 1:]:
            if s_v in lengths:
                u_id, v_id = street_to_id[s_u], street_to_id[s_v]
                pair_paths[(u_id, v_id)] = (lengths[s_v], paths[s_v])

    # Keep the 4 nearest walkable neighbors per node so the graph is connected with meaningful cycles.
    k_neighbors = 4
    chosen_pairs = set()
    for n in district_nodes:
        nid = n["id"]
        incident = []
        for (u, v), (dist, _) in pair_paths.items():
            if u == nid or v == nid:
                incident.append((dist, (u, v)))
        incident.sort(key=lambda x: x[0])
        for _, pair in incident[:k_neighbors]:
            chosen_pairs.add(pair)

    # Guarantee connectivity of mandatory hubs via minimum-length spanning tree fallback.
    full_edges = []
    for (u, v), (dist, _) in pair_paths.items():
        full_edges.append((dist, u, v))
    full_edges.sort()
    parent = {n["id"]: n["id"] for n in district_nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, u, v in full_edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru
            chosen_pairs.add((u, v))

    district_edges = []
    node_type_map = {n["id"]: n["type"] for n in district_nodes}

    for e_idx, (u, v) in enumerate(sorted(chosen_pairs), start=1):
        _, sp_nodes = pair_paths[(u, v)]
        coords, length_m, osm_preshaded = extract_path_coords(G, sp_nodes)
        mid_lat, mid_lon = coords[len(coords) // 2]
        mid_pt = Point(mid_lon, mid_lat)
        heat_zone = classify_heat_zone(
            mid_pt, hot_anom_union, cold_anom_union, uhi_core_union, hvi_gdf
        )
        # Treat direct short corridors between two existing green hubs as pre-shaded canopy links.
        both_green = (
            node_type_map[u] == "green_hub"
            and node_type_map[v] == "green_hub"
            and length_m <= 600.0
        )
        pre_shaded = bool(osm_preshaded or both_green)
        mult = THERMAL_MULTIPLIER[heat_zone]
        weight = 0.0 if pre_shaded else round(length_m * mult, 2)

        district_edges.append(
            {
                "id": f"E{e_idx}",
                "u": u,
                "v": v,
                "length_m": round(length_m, 2),
                "weight": weight,
                "pre_shaded": pre_shaded,
                "heat_zone": heat_zone,
                "thermal_multiplier": mult,
                "coords": coords,
            }
        )

    mandatory_ids = [
        n["id"] for n in district_nodes if n["type"] in ("indoor_hub", "green_hub")
    ]
    baseline_mst = kruskal_mst(mandatory_ids, district_edges)
    optimal_mst_cost = round(baseline_mst["total_cost"], 2)
    budget_limit = round(1.15 * optimal_mst_cost, 2)

    out_dir = os.path.join(DISTRICTS_OUT_DIR, spec["district_id"])
    os.makedirs(out_dir, exist_ok=True)

    clean_nodes_json = [
        {
            "id": n["id"],
            "name": n["name"],
            "type": n["type"],
            "lat": n["lat"],
            "lon": n["lon"],
            "build_cost": n["build_cost"],
        }
        for n in district_nodes
    ]
    clean_edges_json = [
        {
            "id": e["id"],
            "u": e["u"],
            "v": e["v"],
            "length_m": e["length_m"],
            "weight": e["weight"],
            "pre_shaded": e["pre_shaded"],
            "heat_zone": e["heat_zone"],
            "coords": e["coords"],
        }
        for e in district_edges
    ]

    graph_payload = {
        "district_id": spec["district_id"],
        "name": spec["name"],
        "center": spec["center"],
        "budget_limit": budget_limit,
        "optimal_mst_cost": optimal_mst_cost,
        "nodes": clean_nodes_json,
        "edges": clean_edges_json,
    }
    with open(os.path.join(out_dir, "graph.json"), "w", encoding="utf-8") as f:
        json.dump(graph_payload, f, indent=2)

    pd.DataFrame(
        [
            {
                "id": n["id"],
                "name": n["name"],
                "type": n["type"],
                "subtype": n["subtype"],
                "lat": n["lat"],
                "lon": n["lon"],
                "build_cost": n["build_cost"],
            }
            for n in district_nodes
        ]
    ).to_csv(os.path.join(out_dir, "nodes.csv"), index=False)

    pd.DataFrame(
        [
            {
                "id": e["id"],
                "u": e["u"],
                "v": e["v"],
                "length_m": e["length_m"],
                "weight": e["weight"],
                "pre_shaded": e["pre_shaded"],
                "heat_zone": e["heat_zone"],
                "thermal_multiplier": e["thermal_multiplier"],
            }
            for e in district_edges
        ]
    ).to_csv(os.path.join(out_dir, "edges.csv"), index=False)

    hz_counts = pd.Series([e["heat_zone"] for e in district_edges]).value_counts().to_dict()
    preshaded_cnt = sum(1 for e in district_edges if e["pre_shaded"])
    print(
        f"[{spec['district_id']}] nodes={len(district_nodes)} "
        f"(mandatory={len(mandatory_ids)}, candidate={len(district_nodes) - len(mandatory_ids)}), "
        f"edges={len(district_edges)}, pre_shaded={preshaded_cnt}, "
        f"optimal_mst={optimal_mst_cost:.2f}, budget={budget_limit:.2f}, "
        f"connected={baseline_mst['is_connected']}, heat_zones={hz_counts}"
    )


def main():
    print("Loading processed OSM hubs, walkable edges, and ITS UHI/HVI GeoJSONs...")
    hubs_df = pd.read_csv(HUBS_CSV)
    hubs_gdf = gpd.GeoDataFrame(
        hubs_df,
        geometry=gpd.points_from_xy(hubs_df["lon"], hubs_df["lat"]),
        crs=WGS84_CRS,
    )
    edges_gdf = gpd.read_file(EDGES_GPKG).to_crs(WGS84_CRS)
    shaded_keys = load_preshaded_keys()

    uhi_zones = gpd.read_file(UHI_ZONES_GEOJSON).to_crs(WGS84_CRS)
    uhi_anom = gpd.read_file(UHI_ANOMALY_GEOJSON).to_crs(WGS84_CRS)
    hvi_gdf = gpd.read_file(HVI_GEOJSON).to_crs(WGS84_CRS)

    hot_anom = uhi_anom[uhi_anom["class"].astype(str).str.upper() == "HOT"]
    cold_anom = uhi_anom[uhi_anom["class"].astype(str).str.upper() == "COLD"]

    thermal_layers = (
        hot_anom.geometry.union_all() if not hot_anom.empty else None,
        cold_anom.geometry.union_all() if not cold_anom.empty else None,
        uhi_zones.geometry.union_all() if not uhi_zones.empty else None,
        hvi_gdf,
    )

    for spec in DISTRICT_SPECS:
        build_district(spec, hubs_gdf, edges_gdf, shaded_keys, thermal_layers)
    print("All 3 districts exported to data/districts/.")


if __name__ == "__main__":
    main()
