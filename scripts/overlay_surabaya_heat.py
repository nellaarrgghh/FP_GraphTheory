import json
import os

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import minimize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLACE_NAME = "Surabaya, East Java, Indonesia"
THERMAL_IMG = os.path.join(BASE_DIR, "SbyMap_thermo.jpeg")
HUBS_CSV = os.path.join(BASE_DIR, "surabaya_hubs.csv")
EDGES_SAMPLE_CSV = os.path.join(BASE_DIR, "surabaya_edges_sample.csv")
EDGES_GPKG = os.path.join(BASE_DIR, "surabaya_walk_edges.gpkg")
EXTENT_JSON = os.path.join(BASE_DIR, "sby_thermo_extent.json")
OUTPUT_PNG = os.path.join(BASE_DIR, "surabaya_heat_overlay.png")
# Reuse the Overpass/Nominatim responses downloaded by the first extraction run.
OSMNX_CACHE = os.path.join(BASE_DIR, "..", "cache")
WGS84_CRS = "EPSG:4326"

# Mirror order matters: the walk-graph response in cache/ was stored under this URL.
OVERPASS_ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
    "https://overpass-api.de/api",
]

# OSM standard-style water colour, used to find the coastline in the screenshot.
OSM_SEA_RGB = (171, 211, 223)


def load_walk_edges(boundary_poly):
    if os.path.exists(EDGES_GPKG):
        return gpd.read_file(EDGES_GPKG)

    ox.settings.overpass_rate_limit = False
    ox.settings.requests_timeout = 180
    last_err = None
    for endpoint in OVERPASS_ENDPOINTS:
        ox.settings.overpass_url = endpoint
        try:
            graph = ox.graph_from_polygon(boundary_poly, network_type="walk", simplify=True)
            break
        except Exception as err:
            last_err = err
            print(f"Overpass error on {endpoint}: {type(err).__name__}, trying next mirror")
    else:
        raise last_err

    edges = ox.graph_to_gdfs(ox.convert.to_undirected(graph), nodes=False, edges=True).reset_index()
    # Same dedup rule as extract_surabaya_osm.py so edge counts match the proposal table.
    edges["u_min"] = edges[["u", "v"]].min(axis=1)
    edges["v_max"] = edges[["u", "v"]].max(axis=1)
    edges["len_round"] = edges["length"].round(2)
    edges = edges.drop_duplicates(subset=["u_min", "v_max", "len_round"])
    edges = edges[["u_min", "v_max", "length", "geometry"]].copy()
    edges.to_file(EDGES_GPKG, driver="GPKG")
    return edges


def boundary_samples(geom, step_deg=0.0002):
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    chunks = []
    for poly in polys:
        coords = np.asarray(poly.exterior.coords)
        for a, b in zip(coords[:-1], coords[1:]):
            n = max(2, int(np.hypot(*(b - a)) / step_deg))
            chunks.append(np.linspace(a, b, n))
    return np.vstack(chunks)


def calibrate_extent(img_rgb, boundary_geom):
    """Fit lon/lat extent of a north-up screenshot by matching the OSM boundary to its drawn outline."""
    h, w, _ = img_rgb.shape
    px = img_rgb.astype(int)
    sea = np.all(np.abs(px - np.array(OSM_SEA_RGB)) < 10, axis=2)
    sea = ndi.binary_opening(sea, iterations=2)
    sea_edge = sea ^ ndi.binary_erosion(sea)
    spread = px.max(axis=2) - px.min(axis=2)
    outline = (px.mean(axis=2) < 125) & (spread < 45)
    dist = ndi.distance_transform_edt(~(sea_edge | outline))

    pts = boundary_samples(boundary_geom)

    def to_px(p):
        sx, x0, sy, y0 = p
        return (pts[:, 0] - x0) / sx, (pts[:, 1] - y0) / sy

    trunc = 15 * w / 1024

    def cost(p):
        x, y = to_px(p)
        inside = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        if not inside.any():
            return 1e6
        d = ndi.map_coordinates(dist, [y[inside], x[inside]], order=1)
        # Truncated chamfer distance so map labels near the outline cannot dominate the fit.
        return np.mean(np.minimum(d, trunc)) + trunc * (1 - inside.mean())

    minx, miny, maxx, maxy = boundary_geom.bounds
    # Corner seed as image fractions: west tip, east coast, port tip, southern edge.
    x_w, x_e = 0.039 * w, 0.952 * w
    y_n, y_s = 0.015 * h, 0.912 * h
    sx0 = (maxx - minx) / (x_e - x_w)
    sy0 = -(maxy - miny) / (y_s - y_n)
    seed = np.array([sx0, minx - x_w * sx0, sy0, maxy - y_n * sy0])

    best_cost, best_p = None, None
    for dx in np.linspace(-trunc, trunc, 7):
        for dy in np.linspace(-trunc, trunc, 7):
            for s in (0.97, 1.0, 1.03):
                p = seed.copy()
                p[0] *= s
                p[2] *= s
                p[1] += dx * p[0]
                p[3] += dy * p[2]
                c = cost(p)
                if best_cost is None or c < best_cost:
                    best_cost, best_p = c, p

    res = minimize(cost, best_p, method="Nelder-Mead",
                   options=dict(xatol=1e-9, fatol=1e-4, maxiter=4000))
    sx, x0, sy, y0 = res.x
    return {
        "lon_min": float(x0),
        "lon_max": float(x0 + w * sx),
        "lat_min": float(y0 + h * sy),
        "lat_max": float(y0),
        "deg_per_px_x": float(sx),
        "deg_per_px_y": float(-sy),
        "mean_residual_px": float(res.fun),
        "image_size_px": [w, h],
    }


def main():
    ox.settings.use_cache = True
    ox.settings.cache_folder = OSMNX_CACHE
    boundary = ox.geocode_to_gdf(PLACE_NAME).to_crs(WGS84_CRS)
    boundary_geom = boundary.geometry.iloc[0]

    img = np.asarray(Image.open(THERMAL_IMG).convert("RGB"))
    ext = calibrate_extent(img, boundary_geom)
    with open(EXTENT_JSON, "w") as f:
        json.dump(ext, f, indent=2)
    print(f"Thermal image extent: lon {ext['lon_min']:.5f} to {ext['lon_max']:.5f}, "
          f"lat {ext['lat_min']:.5f} to {ext['lat_max']:.5f}")
    print(f"Mean boundary residual: {ext['mean_residual_px']:.2f} px "
          f"(~{ext['mean_residual_px'] * ext['deg_per_px_x'] * 110430:.0f} m)")

    hubs = pd.read_csv(HUBS_CSV)
    indoor = hubs[hubs["hub_category"] == "indoor_cooling_hub"]
    green = hubs[hubs["hub_category"] == "green_cooling_hub"]

    edges = load_walk_edges(boundary_geom)
    sample = pd.read_csv(EDGES_SAMPLE_CSV)
    shaded_rows = sample.loc[sample["is_preshaded"], ["u", "v", "length"]]
    # Length is part of the key because some node pairs are joined by two parallel streets.
    shaded_keys = set(zip(shaded_rows[["u", "v"]].min(axis=1),
                          shaded_rows[["u", "v"]].max(axis=1),
                          shaded_rows["length"].round(2)))
    edge_keys = list(zip(edges["u_min"], edges["v_max"], edges["length"].round(2)))
    edges["is_preshaded"] = [k in shaded_keys for k in edge_keys]

    n_edges = len(edges)
    n_shaded = int(edges["is_preshaded"].sum())
    pct_shaded = 100.0 * n_shaded / n_edges
    print(f"Edges: {n_edges:,} | pre-shaded: {n_shaded:,} ({pct_shaded:.1f}%) | "
          f"indoor hubs: {len(indoor):,} | green hubs: {len(green):,}")

    fig, ax = plt.subplots(figsize=(14, 12.2), dpi=300)
    page_bg = "#F7F6F2"
    ink = "#111827"
    muted = "#374151"
    fig.patch.set_facecolor(page_bg)

    ax.imshow(
        img,
        extent=[ext["lon_min"], ext["lon_max"], ext["lat_min"], ext["lat_max"]],
        aspect="auto",
        alpha=0.85,
        origin="upper",
        zorder=0,
        interpolation="bilinear",
    )
    # Keep screenshot pixels square: the image is Web Mercator, so x/y degree scales differ slightly.
    ax.set_aspect(ext["deg_per_px_x"] / ext["deg_per_px_y"])

    edges[~edges["is_preshaded"]].plot(ax=ax, color="#1F2937", linewidth=0.3, alpha=0.25, zorder=2)

    shaded = edges[edges["is_preshaded"]]
    shaded.plot(
        ax=ax,
        color="#39E75F",
        linewidth=1.1,
        zorder=3,
        path_effects=[pe.Stroke(linewidth=2.0, foreground="#0B3B1E"), pe.Normal()],
    )

    boundary.boundary.plot(ax=ax, color=ink, linewidth=0.9, alpha=0.9, zorder=4)

    ax.scatter(
        green["lon"], green["lat"],
        marker="D", s=20, c="#39E75F", edgecolors="#0B3B1E", linewidths=0.7, zorder=5,
    )
    ax.scatter(
        indoor["lon"], indoor["lat"],
        marker="o", s=13, c="#0B3D91", edgecolors="#FFFFFF", linewidths=0.5, zorder=6,
    )

    ax.set_xlim(ext["lon_min"], ext["lon_max"])
    ax.set_ylim(ext["lat_min"], ext["lat_max"])

    ax.set_title(
        "Surabaya Shade Network (SejukinSBY): Cooling Hubs Overlaid on UHI Thermal Zones",
        fontsize=16, fontweight="bold", color=ink, loc="left", pad=26,
    )
    ax.text(
        0.0, 1.012,
        f"{n_edges:,} walkable segments  |  {len(indoor):,} Indoor Hubs  |  "
        f"{len(green):,} Green Hubs  |  {pct_shaded:.1f}% Pre-Shaded",
        transform=ax.transAxes, fontsize=11, color=muted, ha="left", va="bottom",
    )

    osm_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0B3D91",
               markeredgecolor="#FFFFFF", markersize=7,
               label=f"Indoor Cooling Hubs (n = {len(indoor):,})"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#39E75F",
               markeredgecolor="#0B3B1E", markersize=6.5,
               label=f"Green Cooling Hubs (n = {len(green):,})"),
        Line2D([0], [0], color="#39E75F", lw=1.6,
               path_effects=[pe.Stroke(linewidth=3.0, foreground="#0B3B1E"), pe.Normal()],
               label=f"Pre-shaded segments, within 15 m of park/forest/tree row (n = {n_shaded:,})"),
        Line2D([0], [0], color="#1F2937", lw=1.0, alpha=0.6,
               label=f"Walkable street network (n = {n_edges:,} edges)"),
        Line2D([0], [0], color=ink, lw=1.2, label="Surabaya boundary (OSM)"),
    ]
    # Swatch colours sampled from the ITS map legend; the source map draws Aman as triangles.
    its_handles = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#2F7D32",
               markeredgecolor="#FFFFFF", markersize=10, label="Aman / Low (< 45)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#F9A925",
               markeredgecolor="#FFFFFF", markersize=10, label="Waspada / Moderate (45 to 54)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#EF6C00",
               markeredgecolor="#FFFFFF", markersize=10, label="Siaga / High (55 to 64)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#C62828",
               markeredgecolor="#FFFFFF", markersize=10, label="Awas / Very high (≥ 65)"),
        Patch(facecolor="#C6599A", edgecolor="none", alpha=0.85,
              label="UHI surface layer: hotter zones (magenta/red)"),
        Patch(facecolor="#9DB4E8", edgecolor="none", alpha=0.85,
              label="UHI surface layer: cooler zones (blue)"),
    ]
    legend_style = dict(
        fontsize=9.5, title_fontsize=10, frameon=True, facecolor="#FFFFFF",
        edgecolor="#9CA3AF", framealpha=0.95, labelcolor=ink, borderpad=0.8,
        handlelength=2.2, alignment="left",
    )
    leg_osm = ax.legend(
        handles=osm_handles, loc="upper left", bbox_to_anchor=(0.0, -0.075),
        title="SejukinSBY graph layers (OpenStreetMap)", **legend_style,
    )
    leg_osm.get_title().set_fontweight("bold")
    leg_osm.get_title().set_color(ink)
    ax.add_artist(leg_osm)
    leg_its = ax.legend(
        handles=its_handles, loc="upper right", bbox_to_anchor=(1.0, -0.075),
        title="Kerentanan panas (HVI) · Heat vulnerability, ITS background", **legend_style,
    )
    leg_its.get_title().set_fontweight("bold")
    leg_its.get_title().set_color(ink)
    for leg in (leg_osm, leg_its):
        leg.set_zorder(10)

    # 5 km bar placed in the Madura Strait; 1 deg lon ~ 110.43 km at 7.27 S.
    bar_len = 5.0 / 110.43
    bx1 = ext["lon_max"] - 0.012
    bx0 = bx1 - bar_len
    by = ext["lat_max"] - 0.022
    tick = 0.0015
    for xs, ys, lw in (([bx0, bx1], [by, by], 2.5), ([bx0, bx0], [by - tick, by + tick], 1.6),
                       ([bx1, bx1], [by - tick, by + tick], 1.6)):
        ax.plot(xs, ys, color=ink, linewidth=lw, zorder=10, solid_capstyle="butt")
    ax.text((bx0 + bx1) / 2, by + 0.0025, "5 km", color=ink, fontsize=9,
            ha="center", va="bottom", zorder=10)

    ax.tick_params(colors=muted, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#9CA3AF")
        spine.set_linewidth(0.8)
    ax.set_xlabel("Longitude (°E)", color=muted, fontsize=9.5)
    ax.set_ylabel("Latitude (°S)", color=muted, fontsize=9.5)

    fig.text(
        0.012, 0.012,
        "Background triangles and circles are ITS HVI markers. "
        f"Aligned to OSM boundary, mean residual {ext['mean_residual_px']:.1f} px.",
        ha="left", va="bottom", fontsize=8, color=muted,
    )
    fig.text(
        0.988, 0.012,
        "Sources: OpenStreetMap via OSMnx & Geospatial Lab, Dept. of Geomatics Engineering ITS",
        ha="right", va="bottom", fontsize=8.5, color=ink,
    )

    plt.tight_layout(rect=[0.0, 0.075, 1.0, 0.985])
    plt.savefig(OUTPUT_PNG, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {os.path.abspath(OUTPUT_PNG)}")


if __name__ == "__main__":
    main()
