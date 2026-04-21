"""
Flask backend for YOLO Crowd Density Calculator.
Handles image/video uploads + live webcam frame processing.
"""

import os
import uuid
import time
import base64

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from ultralytics import YOLO

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load a better model for accuracy ──
MODEL_SIZE = "s"  # yolov8s — balanced speed/accuracy
print(f"[INFO] Loading YOLOv8{MODEL_SIZE} model...")
model = YOLO(f"yolov8{MODEL_SIZE}.pt")
print("[INFO] Model loaded.")


# ──────────────────────── helpers ──────────────────────── #

def calculate_density(count, shape):
    area = (shape[0] * shape[1]) / 1000.0
    return round(count / area, 3) if area > 0 else 0.0


def get_status(density):
    if density < 0.5:
        return "LOW"
    elif density < 1.5:
        return "MEDIUM"
    return "HIGH"


def get_status_color_bgr(density):
    if density < 0.5:
        return (0, 255, 0)
    elif density < 1.5:
        return (0, 255, 255)
    return (0, 0, 255)


def generate_heatmap(boxes, frame_shape):
    heatmap = np.zeros((frame_shape[0], frame_shape[1]), dtype=np.float32)
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        radius = max((x2 - x1), (y2 - y1)) // 2
        if radius <= 0:
            radius = 1
        y_lo, y_hi = max(0, cy - radius), min(frame_shape[0], cy + radius)
        x_lo, x_hi = max(0, cx - radius), min(frame_shape[1], cx + radius)
        if y_hi <= y_lo or x_hi <= x_lo:
            continue
        y_coords, x_coords = np.ogrid[y_lo:y_hi, x_lo:x_hi]
        dist_sq = (x_coords - cx) ** 2 + (y_coords - cy) ** 2
        sigma = radius / 2.0
        gaussian = np.exp(-dist_sq / (2 * sigma ** 2))
        heatmap[y_lo:y_hi, x_lo:x_hi] += gaussian
    if heatmap.max() > 0:
        heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.applyColorMap(heatmap.astype(np.uint8), cv2.COLORMAP_JET)


def frame_to_base64(frame, quality=85):
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buffer).decode("utf-8")


def decode_base64_image(b64_string):
    """Decode a base64 image (with or without data URI prefix) into a cv2 frame."""
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    nparr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


# ──────────────────────── routes ──────────────────────── #

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/process-image", methods=["POST"])
def process_image():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    enable_heatmap = request.form.get("heatmap", "false").lower() == "true"
    conf = float(request.form.get("conf", 0.3))

    # Save upload
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    uid = uuid.uuid4().hex[:10]
    input_path = os.path.join(UPLOAD_DIR, f"{uid}{ext}")
    file.save(input_path)

    # Read & detect
    frame = cv2.imread(input_path)
    if frame is None:
        return jsonify({"error": "Could not read image"}), 400

    results = model(frame, conf=conf, classes=[0], verbose=False)
    boxes = results[0].boxes
    count = len(boxes)
    annotated = results[0].plot()
    density = calculate_density(count, frame.shape)
    status = get_status(density)

    # Heatmap
    heatmap_b64 = None
    if enable_heatmap and count > 0:
        heatmap_overlay = generate_heatmap(boxes, frame.shape)
        blended = cv2.addWeighted(annotated, 0.55, heatmap_overlay, 0.45, 0)
        heatmap_b64 = frame_to_base64(blended)

    # Per-person bounding box data
    detections = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf_val = float(box.conf[0])
        detections.append({
            "bbox": [x1, y1, x2, y2],
            "confidence": round(conf_val, 2),
        })

    os.remove(input_path)

    return jsonify({
        "count": count,
        "density": density,
        "status": status,
        "annotated_image": frame_to_base64(annotated),
        "heatmap_image": heatmap_b64,
        "original_image": frame_to_base64(frame),
        "detections": detections,
        "dimensions": {"width": frame.shape[1], "height": frame.shape[0]},
    })


@app.route("/api/process-frame", methods=["POST"])
def process_frame():
    """
    Process a single webcam frame sent as base64.
    Returns annotated frame + stats.  Optimised for speed.
    """
    data = request.get_json(silent=True)
    if not data or "frame" not in data:
        return jsonify({"error": "No frame data"}), 400

    conf = float(data.get("conf", 0.3))
    enable_heatmap = data.get("heatmap", False)

    frame = decode_base64_image(data["frame"])
    if frame is None:
        return jsonify({"error": "Could not decode frame"}), 400

    # Resize for speed if too large (webcam frames are usually 640x480 or 1280x720)
    h, w = frame.shape[:2]
    max_dim = 800
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    results = model(frame, conf=conf, classes=[0], verbose=False)
    boxes = results[0].boxes
    count = len(boxes)
    annotated = results[0].plot()
    density = calculate_density(count, frame.shape)
    status = get_status(density)

    # Optional heatmap
    if enable_heatmap and count > 0:
        hm = generate_heatmap(boxes, frame.shape)
        annotated = cv2.addWeighted(annotated, 0.55, hm, 0.45, 0)

    return jsonify({
        "count": count,
        "density": density,
        "status": status,
        "annotated_frame": frame_to_base64(annotated, quality=75),
    })


@app.route("/api/process-video", methods=["POST"])
def process_video():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    enable_heatmap = request.form.get("heatmap", "false").lower() == "true"
    conf = float(request.form.get("conf", 0.3))
    frame_skip = int(request.form.get("frame_skip", 3))

    ext = os.path.splitext(file.filename)[1] or ".mp4"
    uid = uuid.uuid4().hex[:10]
    input_path = os.path.join(UPLOAD_DIR, f"{uid}{ext}")
    file.save(input_path)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return jsonify({"error": "Could not open video"}), 400

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = os.path.join(OUTPUT_DIR, f"{uid}_out.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))

    frame_idx = 0
    frame_counts = []
    max_count = 0
    total_count_sum = 0
    processed_frames = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % frame_skip != 0:
            continue

        results = model(frame, conf=conf, classes=[0], verbose=False)
        boxes = results[0].boxes
        count = len(boxes)
        annotated = results[0].plot()

        density = calculate_density(count, frame.shape)
        status = get_status(density)
        color = get_status_color_bgr(density)

        if enable_heatmap and count > 0:
            hm = generate_heatmap(boxes, frame.shape)
            annotated = cv2.addWeighted(annotated, 0.55, hm, 0.45, 0)

        # HUD
        overlay = annotated.copy()
        cv2.rectangle(overlay, (10, 10), (310, 130), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)
        cv2.rectangle(annotated, (10, 10), (15, 130), color, -1)

        texts = [
            (f"People: {count}", (255, 255, 255)),
            (f"Density: {density}", (255, 255, 255)),
            (f"Status: {status}", color),
        ]
        for i, (txt, c) in enumerate(texts):
            cv2.putText(annotated, txt, (25, 40 + i * 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 2, cv2.LINE_AA)

        writer.write(annotated)
        frame_counts.append(count)
        max_count = max(max_count, count)
        total_count_sum += count
        processed_frames += 1

    cap.release()
    writer.release()
    os.remove(input_path)

    avg_count = round(total_count_sum / processed_frames, 1) if processed_frames > 0 else 0
    avg_density = calculate_density(int(avg_count), (height, width, 3))

    return jsonify({
        "video_id": uid,
        "total_frames": total_frames,
        "processed_frames": processed_frames,
        "max_count": max_count,
        "avg_count": avg_count,
        "avg_density": avg_density,
        "avg_status": get_status(avg_density),
        "frame_counts": frame_counts,
        "dimensions": {"width": width, "height": height},
    })


@app.route("/api/video/<video_id>")
def serve_video(video_id):
    path = os.path.join(OUTPUT_DIR, f"{video_id}_out.mp4")
    if not os.path.isfile(path):
        return jsonify({"error": "Video not found"}), 404
    return send_file(path, mimetype="video/mp4")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
