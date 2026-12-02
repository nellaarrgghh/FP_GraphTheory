# SejukinSBY Week 14.2 Benchmarks & Worked Test Cases

## 1. Algorithm Cross-Verification (Kruskal's vs Prim's vs NetworkX)

Every district graph is evaluated over its mandatory cooling hubs (`indoor_hub` + `green_hub`). Runtimes for custom `kruskal_mst` and `prim_mst` are averaged over 200 runs in Python 3.11. NetworkX `minimum_spanning_tree` serves only as an external ground-truth check.

| District | Mandatory Hubs (`|V|`) | Total Nodes (incl. Candidates) | Edges (`|E|`) | MST Edges (`|V|-1`) | Pre-Shaded in MST (`w=0`) | Kruskal Cost | Prim Cost | NetworkX Cost | Budget Limit (+15%) | Kruskal Avg (ms) | Prim Avg (ms) | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `its_biologi` (Kampus ITS - Dept. Biologi) | 15 | 18 | 46 | 14 | 6 | 6655.10 | 6655.10 | 6655.10 | 7653.36 | 0.0156 | 0.0132 | PASS |
| `tunjungan_genteng` (Tunjungan - Genteng CBD) | 16 | 19 | 45 | 15 | 11 | 3058.96 | 3058.96 | 3058.96 | 3517.80 | 0.0136 | 0.0135 | PASS |
| `darmo_bungkul` (Darmo - Taman Bungkul) | 16 | 19 | 48 | 15 | 7 | 4366.64 | 4366.64 | 4366.64 | 5021.64 | 0.0145 | 0.0141 | PASS |

### Complexity Analysis
- **Kruskal's (`src/mst_engine.py`)**: $O(|E| \log |E|)$ edge sort plus $O(|E| \cdot \alpha(|V|))$ Union-Find operations with path compression and union by rank.
- **Prim's (`src/mst_engine.py`)**: $O((|V| + |E|) \log |V|)$ binary min-heap (`heapq`) over adjacency lists.
- On sparse planar-like urban street graphs ($|E| \approx 3|V|$), both algorithms execute in well under 0.1 ms per district, enabling live rerouting on every click in the Flask API.

---

## 2. Worked Test Cases

### Case 1: Baseline Optimal MST & Pre-Shaded Prioritization (`its_biologi`)
- **Input**: `selected_edges` = all 14 edges from `kruskal_mst` on `its_biologi` (`E16, E17, E21, E23, E27, E34, E2, E7, E38, E45, E12, E42, E15, E4`).
- **Observed Output**:
  - `total_cost`: `6655.10` (matches `optimal_mst_cost = 6655.10`)
  - `budget_limit`: `7653.36` (`within_budget = True`)
  - `connected_hubs`: `15 / 15` (`is_fully_connected = True`)
  - `redundant_cycle_edges`: `[]`
  - `efficiency_score`: `100.00%`
  - Pre-shaded (`w = 0.0`) corridors selected in MST: `6`

### Case 2: Redundant Cycle Detection (`tunjungan_genteng`)
- **Input**: Optimal MST edges plus one redundant corridor `E4` (`N1 <-> N15`, weight `658.88`, heat zone `hot`).
- **Observed Output**:
  - `redundant_cycle_edges`: `['E4']` (Union-Find flags the exact cycle-closing edge)
  - `total_cost`: `3717.84` vs `optimal_mst_cost = 3058.96`
  - `efficiency_score`: `82.28%`
  - `within_budget`: `False` (budget limit `3517.80`)

### Case 3: Dynamic Roadwork Rerouting & Minimum Spanning Forest Fallback (`darmo_bungkul`)
- **3A. Single-Edge Roadblock**: Blocked MST edge `E34` (`N6 <-> N14`, weight `265.08`).
  - Baseline MST cost: `4366.64` -> Rerouted MST cost: `4618.82` (Prim's: `4618.82`, `is_connected = True`).
- **3B. Disconnected Graph (Minimum Spanning Forest)**: Blocked all 7 edges incident to `N1` (`E1, E2, E3, E4, E5, E6, E7`).
  - Kruskal's: `is_connected = False`, `components = 2`, `total_cost = 6290.31`.
  - Prim's: `is_connected = False`, `components = 2`, `total_cost = 6290.31`.

### Case 4: Heat-Spike Event (1.5x) & Pocket Park Activation (`its_biologi`)
- **Input**: Player keeps baseline edges while activating candidate pocket park `C1` (`build_cost = 120.0`) under a 1.5x heat spike on `['E2', 'E7']`.
- **Observed Output**:
  - Recomputed `optimal_mst_cost` (over mandatory hubs + `C1`): `7662.26`
  - Player `total_cost` (spiked edge weights + `C1` build cost): `7214.82`
  - `is_fully_connected`: `True`
  - `efficiency_score`: `100.00%`
