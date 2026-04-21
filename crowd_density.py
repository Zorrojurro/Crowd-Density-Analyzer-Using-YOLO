"""
YOLO Crowd Density Calculator
Real-time person detection → count → density estimation → visual output.

Usage:
    python crowd_density.py                          # Webcam
    python crowd_density.py --source video.mp4       # Video file
    python crowd_density.py --source image.jpg --mode image  # Single image
    python crowd_density.py --model s                # Use yolov8s model
    python crowd_density.py --heatmap                # Enable density heatmap overlay
    python crowd_density.py --save                   # Save output video/image
"""

import argparse
import time
import os

import cv2
import numpy as np
from ultralytics import YOLO


class CrowdDensityCalculator:
    """Person detection and crowd-density estimation powered by YOLOv8."""

    DENSITY_THRESHOLDS = {
        "LOW": (0.5, (0, 255, 0)),       # Green
        "MEDIUM": (1.5, (0, 255, 255)),  # Yellow
        "HIGH": (float("inf"), (0, 0, 255)),  # Red
    }

    def __init__(self, model_size: str = "n", conf: float = 0.4):
        """
        Args:
            model_size: One of 'n' (nano), 's' (small), 'm' (medium).
            conf: Confidence threshold for detections.
        """
        model_name = f"yolov8{model_size}.pt"
        print(f"[INFO] Loading model: {model_name}")
        self.model = YOLO(model_name)
        self.conf = conf

    # ----- core detection ----- #

    def detect(self, frame: np.ndarray):
        """
        Run YOLOv8 inference on *frame* and return person count,
        annotated frame, and raw boxes.
        """
        results = self.model(frame, conf=self.conf, classes=[0], verbose=False)
        boxes = results[0].boxes
        count = len(boxes)
        annotated = results[0].plot()
        return count, annotated, boxes

    # ----- density helpers ----- #

    @staticmethod
    def calculate_density(count: int, frame_shape: tuple) -> float:
        """People per 1 000 px² (relative density)."""
        area = (frame_shape[0] * frame_shape[1]) / 1000.0
        return round(count / area, 3) if area > 0 else 0.0

    def get_status(self, density: float):
        """Return (label, bgr_color) based on density level."""
        if density < 0.5:
            return "LOW", (0, 255, 0)
        elif density < 1.5:
            return "MEDIUM", (0, 255, 255)
        else:
            return "HIGH", (0, 0, 255)

    # ----- heatmap ----- #

    @staticmethod
    def generate_heatmap(boxes, frame_shape: tuple, alpha: float = 0.45) -> np.ndarray:
        """
        Build a JET colour-map overlay from bounding-box centres using
        Gaussian blobs for a smooth, professional heatmap.
        """
        heatmap = np.zeros((frame_shape[0], frame_shape[1]), dtype=np.float32)

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            radius = max((x2 - x1), (y2 - y1)) // 2

            # Create a Gaussian blob centred on each detection
            y_coords, x_coords = np.ogrid[
                max(0, cy - radius): min(frame_shape[0], cy + radius),
                max(0, cx - radius): min(frame_shape[1], cx + radius),
            ]
            dist_sq = (x_coords - cx) ** 2 + (y_coords - cy) ** 2
            sigma = radius / 2.0 if radius > 0 else 1.0
            gaussian = np.exp(-dist_sq / (2 * sigma ** 2))
            heatmap[
                max(0, cy - radius): min(frame_shape[0], cy + radius),
                max(0, cx - radius): min(frame_shape[1], cx + radius),
            ] += gaussian

        # Normalise & colour
        if heatmap.max() > 0:
            heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_color = cv2.applyColorMap(heatmap.astype(np.uint8), cv2.COLORMAP_JET)
        return heatmap_color

    # ----- overlay helpers ----- #

    @staticmethod
    def _draw_rounded_rect(img, pt1, pt2, color, radius, thickness=-1):
        """Draw a filled rounded rectangle (background for HUD)."""
        x1, y1 = pt1
        x2, y2 = pt2
        r = radius

        # Fill rectangles
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, thickness)

        # Corner circles
        cv2.circle(img, (x1 + r, y1 + r), r, color, thickness)
        cv2.circle(img, (x2 - r, y1 + r), r, color, thickness)
        cv2.circle(img, (x1 + r, y2 - r), r, color, thickness)
        cv2.circle(img, (x2 - r, y2 - r), r, color, thickness)

    def _draw_hud(self, frame, count, density, status, color, fps=None):
        """Draw a semi-transparent HUD panel on the frame."""
        overlay = frame.copy()
        panel_w, panel_h = 320, 170
        margin = 15

        # Semi-transparent dark panel
        self._draw_rounded_rect(
            overlay,
            (margin, margin),
            (margin + panel_w, margin + panel_h),
            (30, 30, 30),
            radius=12,
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title bar accent
        cv2.rectangle(frame, (margin, margin), (margin + 5, margin + panel_h), color, -1)

        # Text
        x_text = margin + 20
        y_start = margin + 35
        line_gap = 35

        items = [
            (f"People Detected: {count}", (255, 255, 255)),
            (f"Density Index:   {density}", (255, 255, 255)),
            (f"Status:          {status}", color),
        ]
        if fps is not None:
            items.append((f"FPS:             {fps:.1f}", (180, 180, 180)))

        for i, (text, text_color) in enumerate(items):
            cv2.putText(
                frame,
                text,
                (x_text, y_start + i * line_gap),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                text_color,
                2,
                cv2.LINE_AA,
            )

        return frame

    # ----- run modes ----- #

    def run_video(self, source=0, enable_heatmap: bool = False, save: bool = False,
                  frame_skip: int = 1):
        """
        Process a video source (webcam or file).

        Args:
            source: 0 for webcam, or a file path string.
            enable_heatmap: Blend a density heatmap onto the output.
            save: Write annotated video to 'output_density.mp4'.
            frame_skip: Process every Nth frame (1 = every frame).
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video source: {source}")
            return

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30

        writer = None
        if save:
            out_path = "output_density.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps_in, (width, height))
            print(f"[INFO] Saving output to {out_path}")

        frame_idx = 0
        prev_time = time.time()

        print("[INFO] Press 'q' to quit.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # Frame skip for performance
            if frame_idx % frame_skip != 0:
                continue

            count, annotated, boxes = self.detect(frame)
            density = self.calculate_density(count, frame.shape)
            status, color = self.get_status(density)

            # Heatmap blend
            if enable_heatmap and len(boxes) > 0:
                heatmap = self.generate_heatmap(boxes, frame.shape)
                annotated = cv2.addWeighted(annotated, 0.6, heatmap, 0.4, 0)

            # FPS
            now = time.time()
            fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0
            prev_time = now

            # HUD overlay
            annotated = self._draw_hud(annotated, count, density, status, color, fps)

            cv2.imshow("Crowd Density Monitor", annotated)

            if writer:
                writer.write(annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print("[INFO] Done.")

    def run_image(self, image_path: str, enable_heatmap: bool = False,
                  save: bool = True):
        """
        Process a single image.

        Args:
            image_path: Path to the input image.
            enable_heatmap: Blend a density heatmap onto the output.
            save: Save annotated image to 'output_density.jpg'.
        """
        if not os.path.isfile(image_path):
            print(f"[ERROR] File not found: {image_path}")
            return None, None

        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[ERROR] Could not read image: {image_path}")
            return None, None

        count, annotated, boxes = self.detect(frame)
        density = self.calculate_density(count, frame.shape)
        status, color = self.get_status(density)

        # Heatmap blend
        if enable_heatmap and len(boxes) > 0:
            heatmap = self.generate_heatmap(boxes, frame.shape)
            annotated = cv2.addWeighted(annotated, 0.6, heatmap, 0.4, 0)

        # HUD
        annotated = self._draw_hud(annotated, count, density, status, color)

        if save:
            out_path = "output_density.jpg"
            cv2.imwrite(out_path, annotated)
            print(f"[INFO] Saved annotated image → {out_path}")

        cv2.imshow("Crowd Density — Result", annotated)
        print(f"\n{'='*40}")
        print(f"  People detected : {count}")
        print(f"  Density index   : {density}")
        print(f"  Status          : {status}")
        print(f"{'='*40}\n")
        print("[INFO] Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        return count, density


# ─────────────────────────────────────────────── #
#                       CLI                        #
# ─────────────────────────────────────────────── #

def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO Crowd Density Calculator — real-time person detection & density estimation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python crowd_density.py                          # Webcam (default)
  python crowd_density.py --source video.mp4       # Video file
  python crowd_density.py --source img.jpg --mode image
  python crowd_density.py --model s --heatmap --save
""",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input source: 0 for webcam, or path to video/image (default: 0).",
    )
    parser.add_argument(
        "--mode",
        choices=["video", "image"],
        default="video",
        help="Processing mode (default: video).",
    )
    parser.add_argument(
        "--model",
        choices=["n", "s", "m"],
        default="n",
        help="YOLOv8 model size: n (nano), s (small), m (medium) (default: n).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Detection confidence threshold (default: 0.4).",
    )
    parser.add_argument(
        "--heatmap",
        action="store_true",
        help="Enable density heatmap overlay.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save annotated output (video → mp4, image → jpg).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Process every Nth frame for faster throughput (default: 1).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    calculator = CrowdDensityCalculator(model_size=args.model, conf=args.conf)

    if args.mode == "image":
        calculator.run_image(
            image_path=args.source,
            enable_heatmap=args.heatmap,
            save=args.save,
        )
    else:
        # Interpret "0" as webcam index
        source = int(args.source) if args.source.isdigit() else args.source
        calculator.run_video(
            source=source,
            enable_heatmap=args.heatmap,
            save=args.save,
            frame_skip=args.frame_skip,
        )


if __name__ == "__main__":
    main()
