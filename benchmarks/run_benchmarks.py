"""Benchmark Kruskal's vs Prim's vs NetworkX across all 3 districts and generate worked_test_cases.md."""

import json
import os
import sys
import time

import networkx as nx

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.mst_engine import evaluate_player_plan, kruskal_mst, prim_mst

DISTRICTS_DIR = os.path.join(ROOT_DIR, "data", "districts")
REPORT_PATH = os.path.join(ROOT_DIR, "benchmarks", "worked_test_cases.md")
DISTRICT_ORDER = ["its_biologi", "tunjungan_genteng", "darmo_bungkul"]
TIMING_REPEATS = 200


def load_graph(district_id):
    path = os.path.join(DISTRICTS_DIR, district_id, "graph.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def nx_reference_mst_cost(node_ids, edges, blocked_edges=None):
    blocked = set(blocked_edges or [])
    node_set = set(node_ids)
    G = nx.Graph()
    G.add_nodes_from(node_ids)
    for e in edges:
        if e["id"] in blocked:
            continue
        if e["u"] in node_set and e["v"] in node_set:
            G.add_edge(e["u"], e["v"], weight=float(e["weight"]), id=e["id"])
    t0 = time.perf_counter()
    T = nx.minimum_spanning_tree(G, weight="weight")
    ms = (time.perf_counter() - t0) * 1000.0
    cost = round(sum(d["weight"] for _, _, d in T.edges(data=True)), 2)
    return cost, T.number_of_edges(), ms


def benchmark_district(district_id):
    graph = load_graph(district_id)
    mandatory_ids = [
        n["id"] for n in graph["nodes"] if n["type"] in ("indoor_hub", "green_hub")
    ]
    all_ids = [n["id"] for n in graph["nodes"]]
    edges = graph["edges"]

    # Warmup and averaged timing over TIMING_REPEATS iterations.
    k_res = kruskal_mst(mandatory_ids, edges)
    p_res = prim_mst(mandatory_ids, edges, start_node=mandatory_ids[0])

    t0 = time.perf_counter()
    for _ in range(TIMING_REPEATS):
        kruskal_mst(mandatory_ids, edges)
    k_avg_ms = ((time.perf_counter() - t0) * 1000.0) / TIMING_REPEATS

    t0 = time.perf_counter()
    for _ in range(TIMING_REPEATS):
        prim_mst(mandatory_ids, edges, start_node=mandatory_ids[0])
    p_avg_ms = ((time.perf_counter() - t0) * 1000.0) / TIMING_REPEATS

    nx_cost, nx_edge_cnt, nx_ms = nx_reference_mst_cost(mandatory_ids, edges)

    assert abs(k_res["total_cost"] - p_res["total_cost"]) < 1e-6, (
        f"Cost mismatch on {district_id}: Kruskal={k_res['total_cost']} vs Prim={p_res['total_cost']}"
    )
    assert abs(k_res["total_cost"] - nx_cost) < 1e-6, (
        f"NetworkX mismatch on {district_id}: custom={k_res['total_cost']} vs nx={nx_cost}"
    )

    preshaded_in_mst = sum(
        1 for e in edges if e["id"] in set(k_res["mst_edges"]) and e["pre_shaded"]
    )
    return {
        "district_id": district_id,
        "name": graph["name"],
        "mandatory_nodes": len(mandatory_ids),
        "total_nodes": len(all_ids),
        "total_edges": len(edges),
        "mst_edge_count": len(k_res["mst_edges"]),
        "preshaded_in_mst": preshaded_in_mst,
        "kruskal_cost": k_res["total_cost"],
        "prim_cost": p_res["total_cost"],
        "nx_cost": nx_cost,
        "budget_limit": graph["budget_limit"],
        "kruskal_ms": round(k_avg_ms, 4),
        "prim_ms": round(p_avg_ms, 4),
        "nx_ms": round(nx_ms, 4),
        "mst_edges": k_res["mst_edges"],
        "graph": graph,
    }


def run_worked_cases(bench_by_id):
    # Case 1: Optimal MST baseline on its_biologi
    b1 = bench_by_id["its_biologi"]
    g1 = b1["graph"]
    ev_opt = evaluate_player_plan(g1, selected_edges=b1["mst_edges"])
    assert ev_opt["is_fully_connected"] and ev_opt["efficiency_score"] == 100.0
    assert ev_opt["within_budget"] and ev_opt["redundant_cycle_edges"] == []

    # Case 2: Cycle detection penalty on tunjungan_genteng
    b2 = bench_by_id["tunjungan_genteng"]
    g2 = b2["graph"]
    mst_set_2 = set(b2["mst_edges"])
    mandatory_set_2 = {n["id"] for n in g2["nodes"] if n["type"] in ("indoor_hub", "green_hub")}
    extra_edge = next(
        e for e in g2["edges"]
        if e["id"] not in mst_set_2 and e["u"] in mandatory_set_2 and e["v"] in mandatory_set_2 and e["weight"] > 0
    )
    ev_cyc = evaluate_player_plan(g2, selected_edges=b2["mst_edges"] + [extra_edge["id"]])
    assert ev_cyc["is_fully_connected"]
    assert ev_cyc["redundant_cycle_edges"] == [extra_edge["id"]]
    assert ev_cyc["efficiency_score"] < 100.0

    # Case 3: Roadblock rerouting & disconnected forest on darmo_bungkul
    b3 = bench_by_id["darmo_bungkul"]
    g3 = b3["graph"]
    mandatory_ids_3 = [n["id"] for n in g3["nodes"] if n["type"] in ("indoor_hub", "green_hub")]
    edge_map_3 = {e["id"]: e for e in g3["edges"]}
    blocked_one = next(eid for eid in b3["mst_edges"] if edge_map_3[eid]["weight"] > 0)
    k_reroute = kruskal_mst(mandatory_ids_3, g3["edges"], blocked_edges=[blocked_one])
    p_reroute = prim_mst(mandatory_ids_3, g3["edges"], start_node=mandatory_ids_3[0], blocked_edges=[blocked_one])
    nx_reroute, _, _ = nx_reference_mst_cost(mandatory_ids_3, g3["edges"], blocked_edges=[blocked_one])
    assert k_reroute["total_cost"] == p_reroute["total_cost"] == nx_reroute

    # Disconnect node N1 completely to verify Minimum Spanning Forest fallback.
    n1_incident = [e["id"] for e in g3["edges"] if e["u"] == "N1" or e["v"] == "N1"]
    k_forest = kruskal_mst(mandatory_ids_3, g3["edges"], blocked_edges=n1_incident)
    p_forest = prim_mst(mandatory_ids_3, g3["edges"], start_node=mandatory_ids_3[0], blocked_edges=n1_incident)
    assert not k_forest["is_connected"] and k_forest["components"] >= 2
    assert k_forest["components"] == p_forest["components"]
    assert abs(k_forest["total_cost"] - p_forest["total_cost"]) < 1e-6

    # Case 4: Heat-spike (1.5x) + pocket park activation on its_biologi
    unshaded_mst_edges = [eid for eid in b1["mst_edges"] if next(e for e in g1["edges"] if e["id"] == eid)["weight"] > 0]
    spiked = unshaded_mst_edges[:2]
    ev_spike = evaluate_player_plan(
        g1,
        selected_edges=b1["mst_edges"],
        activated_parks=["C1"],
        heat_spike_edges=spiked,
    )

    return {
        "case1_opt": ev_opt,
        "case2_extra_edge": extra_edge,
        "case2_cyc": ev_cyc,
        "case3_blocked_edge": edge_map_3[blocked_one],
        "case3_reroute_k": k_reroute,
        "case3_reroute_p": p_reroute,
        "case3_forest_k": k_forest,
        "case3_forest_p": p_forest,
        "case3_isolated_edges": n1_incident,
        "case4_spiked": spiked,
        "case4_eval": ev_spike,
    }


def write_report(results, cases):
    lines = [
        "# SejukinSBY Week 14.2 Benchmarks & Worked Test Cases",
        "",
        "## 1. Algorithm Cross-Verification (Kruskal's vs Prim's vs NetworkX)",
        "",
        f"Every district graph is evaluated over its mandatory cooling hubs (`indoor_hub` + `green_hub`). "
        f"Runtimes for custom `kruskal_mst` and `prim_mst` are averaged over {TIMING_REPEATS} runs in Python 3.11. "
        f"NetworkX `minimum_spanning_tree` serves only as an external ground-truth check.",
        "",
        "| District | Mandatory Hubs (`|V|`) | Total Nodes (incl. Candidates) | Edges (`|E|`) | MST Edges (`|V|-1`) | Pre-Shaded in MST (`w=0`) | Kruskal Cost | Prim Cost | NetworkX Cost | Budget Limit (+15%) | Kruskal Avg (ms) | Prim Avg (ms) | Parity |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['district_id']}` ({r['name']}) | {r['mandatory_nodes']} | {r['total_nodes']} | "
            f"{r['total_edges']} | {r['mst_edge_count']} | {r['preshaded_in_mst']} | "
            f"{r['kruskal_cost']:.2f} | {r['prim_cost']:.2f} | {r['nx_cost']:.2f} | "
            f"{r['budget_limit']:.2f} | {r['kruskal_ms']:.4f} | {r['prim_ms']:.4f} | PASS |"
        )

    b1 = {r["district_id"]: r for r in results}["its_biologi"]
    b2 = {r["district_id"]: r for r in results}["tunjungan_genteng"]
    b3 = {r["district_id"]: r for r in results}["darmo_bungkul"]

    lines += [
        "",
        "### Complexity Analysis",
        "- **Kruskal's (`src/mst_engine.py`)**: $O(|E| \\log |E|)$ edge sort plus $O(|E| \\cdot \\alpha(|V|))$ Union-Find operations with path compression and union by rank.",
        "- **Prim's (`src/mst_engine.py`)**: $O((|V| + |E|) \\log |V|)$ binary min-heap (`heapq`) over adjacency lists.",
        "- On sparse planar-like urban street graphs ($|E| \\approx 3|V|$), both algorithms execute in well under 0.1 ms per district, enabling live rerouting on every click in the Flask API.",
        "",
        "---",
        "",
        "## 2. Worked Test Cases",
        "",
        "### Case 1: Baseline Optimal MST & Pre-Shaded Prioritization (`its_biologi`)",
        f"- **Input**: `selected_edges` = all {b1['mst_edge_count']} edges from `kruskal_mst` on `its_biologi` (`{', '.join(b1['mst_edges'])}`).",
        f"- **Observed Output**:",
        f"  - `total_cost`: `{cases['case1_opt']['total_cost']:.2f}` (matches `optimal_mst_cost = {cases['case1_opt']['optimal_mst_cost']:.2f}`)",
        f"  - `budget_limit`: `{cases['case1_opt']['budget_limit']:.2f}` (`within_budget = {cases['case1_opt']['within_budget']}`)",
        f"  - `connected_hubs`: `{cases['case1_opt']['connected_hubs']} / {cases['case1_opt']['total_mandatory_hubs']}` (`is_fully_connected = {cases['case1_opt']['is_fully_connected']}`)",
        f"  - `redundant_cycle_edges`: `{cases['case1_opt']['redundant_cycle_edges']}`",
        f"  - `efficiency_score`: `{cases['case1_opt']['efficiency_score']:.2f}%`",
        f"  - Pre-shaded (`w = 0.0`) corridors selected in MST: `{b1['preshaded_in_mst']}`",
        "",
        "### Case 2: Redundant Cycle Detection (`tunjungan_genteng`)",
        f"- **Input**: Optimal MST edges plus one redundant corridor `{cases['case2_extra_edge']['id']}` (`{cases['case2_extra_edge']['u']} <-> {cases['case2_extra_edge']['v']}`, weight `{cases['case2_extra_edge']['weight']:.2f}`, heat zone `{cases['case2_extra_edge']['heat_zone']}`).",
        f"- **Observed Output**:",
        f"  - `redundant_cycle_edges`: `{cases['case2_cyc']['redundant_cycle_edges']}` (Union-Find flags the exact cycle-closing edge)",
        f"  - `total_cost`: `{cases['case2_cyc']['total_cost']:.2f}` vs `optimal_mst_cost = {b2['kruskal_cost']:.2f}`",
        f"  - `efficiency_score`: `{cases['case2_cyc']['efficiency_score']:.2f}%`",
        f"  - `within_budget`: `{cases['case2_cyc']['within_budget']}` (budget limit `{b2['budget_limit']:.2f}`)",
        "",
        "### Case 3: Dynamic Roadwork Rerouting & Minimum Spanning Forest Fallback (`darmo_bungkul`)",
        f"- **3A. Single-Edge Roadblock**: Blocked MST edge `{cases['case3_blocked_edge']['id']}` (`{cases['case3_blocked_edge']['u']} <-> {cases['case3_blocked_edge']['v']}`, weight `{cases['case3_blocked_edge']['weight']:.2f}`).",
        f"  - Baseline MST cost: `{b3['kruskal_cost']:.2f}` -> Rerouted MST cost: `{cases['case3_reroute_k']['total_cost']:.2f}` (Prim's: `{cases['case3_reroute_p']['total_cost']:.2f}`, `is_connected = {cases['case3_reroute_k']['is_connected']}`).",
        f"- **3B. Disconnected Graph (Minimum Spanning Forest)**: Blocked all {len(cases['case3_isolated_edges'])} edges incident to `N1` (`{', '.join(cases['case3_isolated_edges'])}`).",
        f"  - Kruskal's: `is_connected = {cases['case3_forest_k']['is_connected']}`, `components = {cases['case3_forest_k']['components']}`, `total_cost = {cases['case3_forest_k']['total_cost']:.2f}`.",
        f"  - Prim's: `is_connected = {cases['case3_forest_p']['is_connected']}`, `components = {cases['case3_forest_p']['components']}`, `total_cost = {cases['case3_forest_p']['total_cost']:.2f}`.",
        "",
        "### Case 4: Heat-Spike Event (1.5x) & Pocket Park Activation (`its_biologi`)",
        f"- **Input**: Player keeps baseline edges while activating candidate pocket park `C1` (`build_cost = 120.0`) under a 1.5x heat spike on `{cases['case4_spiked']}`.",
        f"- **Observed Output**:",
        f"  - Recomputed `optimal_mst_cost` (over mandatory hubs + `C1`): `{cases['case4_eval']['optimal_mst_cost']:.2f}`",
        f"  - Player `total_cost` (spiked edge weights + `C1` build cost): `{cases['case4_eval']['total_cost']:.2f}`",
        f"  - `is_fully_connected`: `{cases['case4_eval']['is_fully_connected']}`",
        f"  - `efficiency_score`: `{cases['case4_eval']['efficiency_score']:.2f}%`",
        "",
    ]

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Benchmark report written to {REPORT_PATH}")


def main():
    results = [benchmark_district(did) for did in DISTRICT_ORDER]
    bench_by_id = {r["district_id"]: r for r in results}
    cases = run_worked_cases(bench_by_id)
    write_report(results, cases)

    print("\nDistrict Benchmark Summary:")
    for r in results:
        print(
            f"  {r['district_id']:<18} | V={r['mandatory_nodes']:>2} | E={r['total_edges']:>2} | "
            f"Kruskal={r['kruskal_cost']:>8.2f} ({r['kruskal_ms']:.4f} ms) | "
            f"Prim={r['prim_cost']:>8.2f} ({r['prim_ms']:.4f} ms) | "
            f"NX={r['nx_cost']:>8.2f} | PARITY OK"
        )


if __name__ == "__main__":
    main()
