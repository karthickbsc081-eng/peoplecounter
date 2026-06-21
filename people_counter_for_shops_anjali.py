# ─────────────────────────────────────────────────────────────
# Download all the necessaryh libraries
# ─────────────────────────────────────────────────────────────
import cv2
import torch
import numpy as np
import warnings
import sys
import time
import csv
import os
from math import ceil
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings("ignore")
print("Libraries imported")

# ─────────────────────────────────────────────────────────────
# CONFIG  — tweak these as needed
# ─────────────────────────────────────────────────────────────

CAMERA_INDEX    = 0        # 0 = default webcam, 1 = second cam, etc.
CONFIDENCE      = 0.45     # detection confidence threshold (0–1)
WINDOW_NAME     = "People Counter  |  Press Q to quit"
SHOW_FPS        = True
MAX_OCCUPANCY   = 10       # show red warning banner above this count
LOG_INTERVAL    = 2.0      # seconds between each CSV log entry
CSV_FILE        = "people_count_log.csv"

# Duplicate suppression — two boxes are the "same person" if their
# centres are closer than this many pixels
IOU_DEDUP_THRESH = 0.35    # IoU threshold; boxes above this are duplicates


# ─────────────────────────────────────────────────────────────
# CSV setup
# ─────────────────────────────────────────────────────────────
def init_csv(path: str) -> None:
    """Create CSV with header if it does not already exist."""
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "window_start",
                "window_end",
                "avg_people_count (ceil)",
                "per_person_accuracy_scores",
                "num_accuracy_samples",
            ])
        print(f"CSV created: {os.path.abspath(path)}")
    else:
        print(f"Appending to existing CSV: {os.path.abspath(path)}")



def write_csv_row(
    path: str,
    window_start: str,
    window_end: str,
    avg_count: int,
    accuracy_scores: list,
) -> None:
    """Append one 2-second summary row to the CSV."""
    scores_str = " | ".join(f"{s:.1%}" for s in accuracy_scores) if accuracy_scores else "—"
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            window_start,
            window_end,
            avg_count,
            scores_str,
            len(accuracy_scores),
        ])


# ─────────────────────────────────────────────────────────────
# Duplicate suppression via IoU
# ─────────────────────────────────────────────────────────────
def compute_iou(boxA, boxB) -> float:
    """Intersection-over-Union for two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


def remove_duplicates(detections: list) -> list:

    detections = sorted(detections, key=lambda d: d[4], reverse=True)
    kept = []
    for det in detections:
        is_dup = False
        for k in kept:
            if compute_iou(det[:4], k[:4]) >= IOU_DEDUP_THRESH:
                is_dup = True
                break
        if not is_dup:
            kept.append(det)
    return kept


# ─────────────────────────────────────────────────────────────
# Load YOLOv5n model (downloads ~4 MB on first run)
# ─────────────────────────────────────────────────────────────
print("Loading YOLOv5 model…")
try:
    model = torch.hub.load(
        "ultralytics/yolov5",
        "yolov5n",
        pretrained=True,
        verbose=False,
    )
except Exception as e:
    print(f"Model load failed: {e}")
    print("   Make sure you have internet access and ultralytics installed.")
    sys.exit(1)

model.classes = [0]         # class 0 = person
model.conf    = CONFIDENCE
model.iou     = 0.45
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model ready — device: {device.upper()}")

# ─────────────────────────────────────────────────────────────
# Open webcam
# ─────────────────────────────────────────────────────────────
print(f"Opening camera index {CAMERA_INDEX}…")
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"Cannot open camera {CAMERA_INDEX}.")
    print("   Try CAMERA_INDEX = 1 or check if another app is using the camera.")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
cap.set(cv2.CAP_PROP_FPS,           30)

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera opened — {actual_w}×{actual_h}")
print(f"\n  Window opening… Press  Q  inside the window to stop.\n")

init_csv(CSV_FILE)

# ─────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────
NAVY   = (42,  27,  13)
GREEN  = (80, 200,  80)
RED    = (60,  60, 200)
TEAL   = (180, 200, 0)
WHITE  = (255, 255, 255)
BLACK  = (0,   0,   0)
YELLOW = (0,  220, 220)


def draw_box(frame, x1, y1, x2, y2, conf, person_idx):
    """Draw bounding box with person index + accuracy score."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)

    label = f"P{person_idx}  {conf:.1%}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), GREEN, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLACK, 1, cv2.LINE_AA)

    # Accuracy bar (width proportional to confidence, drawn at bottom of box)
    bar_w    = x2 - x1
    filled_w = int(bar_w * conf)
    bar_y    = y2 + 4
    bar_h    = 6
    bar_color = GREEN if conf >= 0.7 else YELLOW if conf >= 0.5 else RED
    cv2.rectangle(frame, (x1, bar_y), (x2, bar_y + bar_h), (50, 50, 50), -1)
    cv2.rectangle(frame, (x1, bar_y), (x1 + filled_w, bar_y + bar_h), bar_color, -1)


def draw_hud(frame, count, fps, w, h, next_log_in: float):
    # Top header strip
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (13, 27, 42), -1)
    frame = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)

    # Count badge
    badge_bg = RED if count >= MAX_OCCUPANCY else GREEN
    text     = f"  {count} {'Person' if count == 1 else 'People'} in Frame  "
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cv2.rectangle(frame, (8, 8), (8 + tw + 4, 8 + th + 12), badge_bg, -1)
    cv2.putText(frame, text, (10, 8 + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, WHITE, 2, cv2.LINE_AA)

    # FPS
    if SHOW_FPS:
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 180, 200), 2, cv2.LINE_AA)

    # CSV countdown
    cv2.putText(frame, f"CSV log in: {next_log_in:.1f}s", (w - 210, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 160, 100), 1, cv2.LINE_AA)

    # Capacity warning banner (bottom)
    if count >= MAX_OCCUPANCY:
        cv2.rectangle(frame, (0, h - 42), (w, h), (0, 0, 180), -1)
        warn = f"⚠  CAPACITY REACHED: {count} / {MAX_OCCUPANCY}"
        cv2.putText(frame, warn, (w // 2 - 200, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)

    return frame


# ─────────────────────────────────────────────────────────────
# 2-second window accumulators
# ─────────────────────────────────────────────────────────────
window_counts     = []          # count of unique people per frame in this window
window_conf_lists = []          # list of confidence lists per frame
window_start_ts   = datetime.now().strftime("%H:%M:%S")
t_window_start    = time.time()

# ─────────────────────────────────────────────────────────────
# Main detection loop
# ─────────────────────────────────────────────────────────────
fps_hist   = []
t_prev     = time.time()
last_count = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print(" Frame capture failed — retrying…")
            time.sleep(0.05)
            continue

        h, w = frame.shape[:2]

        # ── YOLOv5 inference ──────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            results = model(rgb, size=640)

        dets        = results.xyxy[0].cpu().numpy()
        person_dets = dets[dets[:, 5] == 0]   # class 0 = person

        # Build raw detection list [(x1,y1,x2,y2,conf), ...]
        raw = []
        for d in person_dets:
            x1, y1, x2, y2, conf = (
                int(d[0]), int(d[1]), int(d[2]), int(d[3]), float(d[4])
            )
            x1 = max(0, x1);  y1 = max(0, y1)
            x2 = min(w-1, x2); y2 = min(h-1, y2)
            if x2 > x1 and y2 > y1:
                raw.append((x1, y1, x2, y2, conf))

        # ── Remove duplicates (IoU-based) ─────────────────────
        unique_dets = remove_duplicates(raw)

        # ── Draw each unique person ───────────────────────────
        frame_confs = []
        for idx, (x1, y1, x2, y2, conf) in enumerate(unique_dets, start=1):
            draw_box(frame, x1, y1, x2, y2, conf, idx)
            frame_confs.append(conf)

        count      = len(unique_dets)
        last_count = count

        # ── Accumulate for 2-second window ────────────────────
        window_counts.append(count)
        window_conf_lists.append(frame_confs)

        # ── FPS ───────────────────────────────────────────────
        now = time.time()
        fps_hist.append(1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        if len(fps_hist) > 15:
            fps_hist.pop(0)
        fps = sum(fps_hist) / len(fps_hist)

        # ── 2-second CSV flush ────────────────────────────────
        elapsed       = now - t_window_start
        next_log_in   = max(0.0, LOG_INTERVAL - elapsed)

        if elapsed >= LOG_INTERVAL:
            window_end_ts = datetime.now().strftime("%H:%M:%S")

            # ceil of mean count across all frames in window
            avg_count = ceil(sum(window_counts) / len(window_counts)) if window_counts else 0

            # Flatten all per-frame confidence scores into one list
            all_confs = [c for frame_list in window_conf_lists for c in frame_list]

            write_csv_row(
                CSV_FILE,
                window_start_ts,
                window_end_ts,
                avg_count,
                all_confs,
            )

            samples = len(all_confs)
            avg_acc = (sum(all_confs) / samples) if samples else 0
            print(
                f"[{window_end_ts}] Logged → avg people: {avg_count} "
                f"| accuracy samples: {samples} "
                f"| mean accuracy: {avg_acc:.1%}"
            )

            # Reset window
            window_counts.clear()
            window_conf_lists.clear()
            window_start_ts = datetime.now().strftime("%H:%M:%S")
            t_window_start  = time.time()
            next_log_in     = LOG_INTERVAL

        # ── Draw HUD ──────────────────────────────────────────
        frame = draw_hud(frame, count, fps, w, h, next_log_in)

        # ── Show window ───────────────────────────────────────
        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            print("Stopped by user.")
            break

except KeyboardInterrupt:
    print("\nInterrupted.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    for _ in range(5):
        cv2.waitKey(1)

    print(f"\n{'─'*45}")
    print(f"  Last count  : {last_count} people")
    print(f"  CSV saved   : {os.path.abspath(CSV_FILE)}")
    print(f"  Camera      : released")
    print(f"  Window      : closed")
    print(f"{'─'*45}")