"""
Lightweight prediction API server for CodeCure frontend.
Wraps unified_pipeline.py functions and serves predictions via HTTP.

Run: python backend_api.py
     Frontend will POST to http://localhost:5000/api/predict
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

# Add repo root to path so we can import unified_pipeline
REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))

# Import prediction functions
try:
    from unified_pipeline import (
        extract_zinc_features,
        predict_zinc_properties,
        extract_tox21_features,
        predict_tox21_endpoints,
        calculate_overall_risk,
        explain_models_for_smiles,
    )
except ImportError as e:
    print(f"❌ Failed to import from unified_pipeline: {e}")
    sys.exit(1)


class PredictionHandler(BaseHTTPRequestHandler):
    """HTTP request handler for prediction API."""

    def do_GET(self):
        """Handle GET requests (health check / info)."""
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        info = {"status": "ok", "service": "CodeCure Prediction API", "version": "1.0"}
        self.wfile.write(json.dumps(info).encode("utf-8"))

    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        """Handle POST requests."""
        if self.path == "/api/predict":
            return self.handle_predict()
        
        self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps({"error": "Not found"}).encode("utf-8"))

    def handle_predict(self):
        """Handle prediction request."""
        try:
            print(f"[{time.strftime('%H:%M:%S')}] 📨 Received prediction request")
            content_len = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_len).decode("utf-8")
            payload = json.loads(body)

            smiles = (payload.get("smiles") or "").strip()
            explain = bool(payload.get("explain", False))

            if not smiles:
                return self.json_response({"error": "Missing SMILES"}, 400)

            print(f"[{time.strftime('%H:%M:%S')}] 🧪 Extracting features for: {smiles}")
            # Extract features
            zinc_features, zinc_metadata = extract_zinc_features(smiles)
            tox21_features, tox21_metadata = extract_tox21_features(smiles)

            if zinc_features is None:
                return self.json_response(
                    {"error": f"Invalid SMILES: {zinc_metadata.get('error', 'unknown error')}"}, 400
                )

            print(f"[{time.strftime('%H:%M:%S')}] 🎯 Running predictions...")
            # Predictions
            zinc_props = predict_zinc_properties(zinc_features, smiles=smiles)
            tox21_preds = predict_tox21_endpoints(tox21_features)
            risk = calculate_overall_risk(zinc_props, tox21_preds)

            # Explanations (if requested)
            explanations = {}
            if explain:
                try:
                    print(f"[{time.strftime('%H:%M:%S')}] 📊 Generating SHAP explanations...")
                    with tempfile.TemporaryDirectory() as tmpdir:
                        explanations = explain_models_for_smiles(
                            smiles=smiles,
                            zinc_features=zinc_features,
                            tox21_features=tox21_features,
                            zinc_props=zinc_props,
                            tox21_preds=tox21_preds,
                            out_dir=Path(tmpdir),
                            top_k=10,
                        )
                except Exception as e:
                    print(f"⚠️  Explanation generation failed: {e}")

            # Build response
            response = {
                "smiles": smiles,
                "tox21_endpoints": tox21_preds,
                "zinc_properties": zinc_props,
                "risk_assessment": risk,
                "structural_alerts": zinc_metadata.get("alerts", []),
                "explanations": explanations,
            }

            print(f"[{time.strftime('%H:%M:%S')}] ✅ Returning response")
            self.json_response(response, 200)

        except json.JSONDecodeError:
            self.json_response({"error": "Invalid JSON"}, 400)
        except Exception as e:
            print(f"❌ Error: {e}")
            traceback.print_exc()
            self.json_response({"error": str(e)}, 500)

    def json_response(self, data: dict[str, Any], status: int = 200):
        """Send JSON response."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))

    def log_message(self, format, *args):
        """Suppress default logging."""
        pass


def main():
    PORT = 5000
    server_address = ("", PORT)
    httpd = HTTPServer(server_address, PredictionHandler)

    print(f"\n🚀 CodeCure Prediction API Server")
    print(f"{'='*50}")
    print(f"Listening on http://localhost:{PORT}")
    print(f"Frontend connects to http://localhost:{PORT}/api/predict")
    print(f"\nTo stop: press Ctrl+C")
    print(f"{'='*50}\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n⏹️  Server stopped.")
        sys.exit(0)


if __name__ == "__main__":
    main()
