from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path

app = Flask(__name__)
CORS(app)

LABELS = ["angry","happy","sad"]   # change later to your real classes

@app.route("/predict/image", methods=["POST"])
def predict_image():
    if "file" not in request.files:
        return jsonify({"error":"No file provided"}), 400
    f = request.files["file"]
    # dummy prediction — safe JSON shape the frontend expects
    pred_idx = 1
    conf = 0.95
    return jsonify({"label": LABELS[pred_idx], "index": pred_idx, "confidence": conf, "filename": f.filename}), 200

@app.route("/predict/video", methods=["POST"])
def predict_video():
    if "file" not in request.files:
        return jsonify({"error":"No file provided"}), 400
    f = request.files["file"]
    pred_idx = 0
    conf = 0.85
    return jsonify({"label": LABELS[pred_idx], "index": pred_idx, "confidence": conf, "filename": f.filename}), 200

@app.route("/predict/frame", methods=["POST"])
def predict_frame():
    data = request.get_json(silent=True) or {}
    pred_idx = 2
    conf = 0.60
    return jsonify({"label": LABELS[pred_idx], "index": pred_idx, "confidence": conf}), 200

@app.route("/classes")
def classes():
    return jsonify({"classes": LABELS})

@app.route("/")
def home():
    return "Server running"

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
