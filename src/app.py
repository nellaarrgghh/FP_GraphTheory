"""Flask REST API for SejukinSBY serving district graphs and live MST evaluation."""

import json
import os
import sys

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.mst_engine import evaluate_player_plan

DISTRICTS_DIR = os.path.join(ROOT_DIR, "data", "districts")
WEB_DIR = os.path.join(ROOT_DIR, "web")

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="")
CORS(app)


def _load_district(district_id):
    # Prevent path traversal by restricting district_id to plain folder names.
    if not district_id or "/" in district_id or "\\" in district_id or ".." in district_id:
        return None
    graph_path = os.path.join(DISTRICTS_DIR, district_id, "graph.json")
    if not os.path.isfile(graph_path):
        return None
    with open(graph_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.route("/")
def serve_index():
    index_path = os.path.join(WEB_DIR, "index.html")
    if os.path.isfile(index_path) and os.path.getsize(index_path) > 0:
        return send_from_directory(WEB_DIR, "index.html")
    return jsonify({"service": "SejukinSBY API", "endpoints": ["/api/districts", "/api/district/<id>", "/api/evaluate"]})


@app.route("/api/districts", methods=["GET"])
def list_districts():
    summaries = []
    if not os.path.isdir(DISTRICTS_DIR):
        return jsonify(summaries)

    for entry in sorted(os.listdir(DISTRICTS_DIR)):
        graph = _load_district(entry)
        if not graph:
            continue
        summaries.append(
            {
                "district_id": graph["district_id"],
                "name": graph["name"],
                "center": graph.get("center"),
                "node_count": len(graph.get("nodes", [])),
                "edge_count": len(graph.get("edges", [])),
                "budget_limit": graph["budget_limit"],
                "optimal_mst_cost": graph["optimal_mst_cost"],
            }
        )
    return jsonify(summaries)


@app.route("/api/district/<district_id>", methods=["GET"])
def get_district(district_id):
    graph = _load_district(district_id)
    if graph is None:
        return jsonify({"error": f"Unknown district: {district_id}"}), 404
    return jsonify(graph)


@app.route("/api/evaluate", methods=["POST"])
def evaluate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    district_id = payload.get("district_id")
    graph = _load_district(district_id)
    if graph is None:
        return jsonify({"error": f"Unknown district: {district_id}"}), 404

    result = evaluate_player_plan(
        graph=graph,
        selected_edges=payload.get("selected_edges", []),
        activated_parks=payload.get("activated_parks", []),
        blocked_edges=payload.get("blocked_edges", []),
        heat_spike_edges=payload.get("heat_spike_edges", []),
    )
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
