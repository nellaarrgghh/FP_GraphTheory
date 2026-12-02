# FP_GraphTheory

**Group 6** 

| Name                 | NRP        | Class |
| -------------------- | ---------- | ----- |
| Lina Fatima Azzahra Badr | 5025251168 | IUP   |
| Naila Sa'ada Cahyani | 5025251258 | IUP   |

# Structure
```text
FP_GraphTheory/
├── README.md
├── AI_DISCLOSURE.md
├── requirements.txt              # flask, flask-cors, geopandas, networkx, pillow, numpy
│
├── assets/
│   ├── SbyMap_thermo.jpeg
│   ├── sby_thermo_extent.json
│   └── surabaya_heat_overlay.png
│
├── data/                         # [Nel] 
│   ├── processed/                # [Nel] 
│   │   ├── surabaya_hubs.csv         
│   │   ├── surabaya_edges_sample.csv 
│   │   └── surabaya_walk_edges.gpkg  
│   │
│   └── districts/                # [Nel]
│       ├── its_biologi/
│       │   ├── nodes.csv         
│       │   ├── edges.csv         
│       │   └── graph.json        
│       │
│       ├── tunjungan_genteng/
│       │   ├── nodes.csv
│       │   ├── edges.csv
│       │   └── graph.json
│       │
│       └── darmo_bungkul/
│           ├── nodes.csv
│           ├── edges.csv
│           └── graph.json
│
├── scripts/                      
│   ├── extract_surabaya_osm.py
│   ├── overlay_surabaya_heat.py
│   └── build_districts.py
│
├── src/                          # [Nel] 
│   ├── mst_engine.py             # Kruskal's, Prim's, Union-Find cycle check, dynamic rerouting
│   └── app.py                    # Flask/FastAPI server (also serves /web static files)
│
├── web/                          # [Lina]
│   ├── index.html                # Retro pixel layout matching Slide 6 mockup (use pastel colors with cute theme pls thx)
│   ├── style.css                 # Styling, colors, and legend
│   ├── map.js                    # Leaflet map, node/edge rendering, dashed gold MST layer
│   └── api.js                    # Fetch calls to /api/* (with fallback to local mock JSON)
│
└── benchmarks/                   # [Nel]
    ├── run_benchmarks.py
    └── worked_test_cases.md
```