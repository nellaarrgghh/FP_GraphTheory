"""Core Graph Theory engine for SejukinSBY (Union-Find, Kruskal's, Prim's)."""

from collections import defaultdict
import heapq
import time


class DisjointSetUnion:
    """Disjoint Set Union with path compression and union by rank."""

    def __init__(self, elements):
        self.parent = {x: x for x in elements}
        self.rank = {x: 0 for x in elements}
        self._components = len(self.parent)

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self._components -= 1
        return True

    @property
    def components(self):
        return self._components


def _extract_node_ids(nodes):
    if not nodes:
        return []
    if isinstance(nodes[0], dict):
        return [n["id"] for n in nodes]
    return list(nodes)


def kruskal_mst(nodes, edges, blocked_edges=None):
    """Compute a Minimum Spanning Tree (or Forest if disconnected) via Kruskal's algorithm."""
    t0 = time.perf_counter()
    node_ids = _extract_node_ids(nodes)
    node_set = set(node_ids)
    blocked = set(blocked_edges or [])

    valid_edges = [
        e for e in edges
        if e["id"] not in blocked and e["u"] in node_set and e["v"] in node_set
    ]
    # Sort by weight ascending so w=0 pre-shaded corridors are always chosen first.
    valid_edges.sort(key=lambda e: (float(e["weight"]), e["id"]))

    dsu = DisjointSetUnion(node_ids)
    mst_edges = []
    total_cost = 0.0

    for e in valid_edges:
        if dsu.union(e["u"], e["v"]):
            mst_edges.append(e["id"])
            total_cost += float(e["weight"])
            if dsu.components == 1:
                break

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    components = dsu.components if node_ids else 0
    return {
        "mst_edges": mst_edges,
        "total_cost": round(total_cost, 2),
        "is_connected": components == 1,
        "components": components,
        "runtime_ms": round(runtime_ms, 4),
    }


def prim_mst(nodes, edges, start_node=None, blocked_edges=None):
    """Compute a Minimum Spanning Tree (or Forest if disconnected) via Prim's algorithm."""
    t0 = time.perf_counter()
    node_ids = _extract_node_ids(nodes)
    node_set = set(node_ids)
    blocked = set(blocked_edges or [])

    adj = defaultdict(list)
    for e in edges:
        if e["id"] in blocked:
            continue
        u, v = e["u"], e["v"]
        if u in node_set and v in node_set:
            w = float(e["weight"])
            adj[u].append((w, e["id"], v))
            adj[v].append((w, e["id"], u))

    visited = set()
    mst_edges = []
    total_cost = 0.0
    components = 0

    order = list(node_ids)
    if start_node is not None and start_node in node_set:
        order = [start_node] + [n for n in node_ids if n != start_node]

    for seed in order:
        if seed in visited:
            continue
        components += 1
        visited.add(seed)
        heap = []
        for w, eid, nbr in adj[seed]:
            if nbr not in visited:
                heapq.heappush(heap, (w, eid, nbr))

        while heap:
            w, eid, nxt = heapq.heappop(heap)
            if nxt in visited:
                continue
            visited.add(nxt)
            mst_edges.append(eid)
            total_cost += w
            for nw, neid, nbr in adj[nxt]:
                if nbr not in visited:
                    heapq.heappush(heap, (nw, neid, nbr))

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mst_edges": mst_edges,
        "total_cost": round(total_cost, 2),
        "is_connected": components == 1,
        "components": components,
        "runtime_ms": round(runtime_ms, 4),
    }


def evaluate_player_plan(
    graph,
    selected_edges,
    activated_parks=None,
    blocked_edges=None,
    heat_spike_edges=None,
    heat_spike_multiplier=1.5,
):
    """Evaluate a player's selected corridors and pocket parks against the live optimal MST."""
    nodes = graph["nodes"]
    edges = graph["edges"]
    node_by_id = {n["id"]: n for n in nodes}

    mandatory_ids = [
        n["id"] for n in nodes if n["type"] in ("indoor_hub", "green_hub")
    ]
    mandatory_set = set(mandatory_ids)

    activated_set = {
        pid for pid in (activated_parks or [])
        if pid in node_by_id and node_by_id[pid]["type"] == "candidate_park"
    }
    active_ids = mandatory_ids + sorted(activated_set)
    active_set = set(active_ids)

    blocked_set = set(blocked_edges or [])
    spike_set = set(heat_spike_edges or [])

    # Apply heat-spike multiplier to affected unshaded edges for both player and optimal MST.
    effective_edges = []
    edge_by_id = {}
    for e in edges:
        w = float(e["weight"])
        if e["id"] in spike_set and w > 0.0:
            w = round(w * heat_spike_multiplier, 2)
        eff = dict(e, weight=w)
        effective_edges.append(eff)
        edge_by_id[e["id"]] = eff

    park_cost = sum(float(node_by_id[pid].get("build_cost", 0.0)) for pid in activated_set)

    dsu = DisjointSetUnion(active_ids)
    edge_cost = 0.0
    redundant_cycle_edges = []
    seen_selected = set()

    for eid in (selected_edges or []):
        if eid in seen_selected or eid in blocked_set or eid not in edge_by_id:
            continue
        seen_selected.add(eid)
        e = edge_by_id[eid]
        if e["u"] not in active_set or e["v"] not in active_set:
            continue
        edge_cost += e["weight"]
        if not dsu.union(e["u"], e["v"]):
            redundant_cycle_edges.append(eid)

    total_cost = round(edge_cost + park_cost, 2)

    # Count mandatory hubs in the largest connected component.
    comp_hub_counts = defaultdict(int)
    for hid in mandatory_ids:
        comp_hub_counts[dsu.find(hid)] += 1
    connected_hubs = max(comp_hub_counts.values(), default=0)
    total_mandatory = len(mandatory_ids)
    is_fully_connected = total_mandatory > 0 and connected_hubs == total_mandatory

    optimal_res = kruskal_mst(active_ids, effective_edges, blocked_edges=blocked_set)
    optimal_cost = optimal_res["total_cost"]

    budget_limit = graph.get("budget_limit")
    if budget_limit is None:
        base_res = kruskal_mst(mandatory_ids, edges)
        budget_limit = round(1.15 * base_res["total_cost"], 2)
    else:
        budget_limit = round(float(budget_limit), 2)

    if is_fully_connected and total_cost > 0:
        efficiency_score = min(100.0, (optimal_cost / total_cost) * 100.0)
    elif is_fully_connected and total_cost == 0 and optimal_cost == 0:
        efficiency_score = 100.0
    else:
        efficiency_score = 0.0

    return {
        "total_cost": total_cost,
        "budget_limit": budget_limit,
        "within_budget": total_cost <= budget_limit,
        "connected_hubs": connected_hubs,
        "total_mandatory_hubs": total_mandatory,
        "is_fully_connected": is_fully_connected,
        "redundant_cycle_edges": redundant_cycle_edges,
        "efficiency_score": round(efficiency_score, 2),
        "optimal_mst_cost": round(optimal_cost, 2),
        "optimal_mst_edges": optimal_res["mst_edges"],
    }
