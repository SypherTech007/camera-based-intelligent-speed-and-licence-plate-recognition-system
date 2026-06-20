def process_frame(frame):
    """
    Takes a single frame and returns detections
    """
    results = model(frame)

    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # 👉 Replace this with your actual plate extraction logic
            plate = ""

            # if you already have OCR in your code, plug it here

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "plate": plate
            })

    return detections
import os
import re
import json
import cv2
import csv
import time
import sys
import requests
import numpy as np
from datetime import datetime
from collections import defaultdict

from ultralytics import YOLO
import easyocr

try:
    from frsc_lookup import lookup_plate_frsc
except ImportError:
    lookup_plate_frsc = None

# ---------------------------
# Paths (VPS)
# ---------------------------
VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "input.mp4"
MODEL_PATH = "license_plate_detector.pt"

# Your Flask/Gunicorn app runs behind nginx publicly, but locally it's on 127.0.0.1:5001
FINAL_EVENT_URL = "http://127.0.0.1:5001/final_event"

# Output artifacts (optional)
OUT_ANNOTATED_VIDEO = "plates_output.mp4"
OUT_EVENTS_CSV = "plates_events.csv"
OUT_FINAL_CSV = "plates_final.csv"

CROPS_DIR = "plate_crops"
os.makedirs(CROPS_DIR, exist_ok=True)

# ---------------------------
# Tuning knobs
# ---------------------------
YOLO_CONF = 0.40              # raise if too many false detections, lower if missing plates
FRAME_STRIDE = 2              # analyze every Nth frame for speed (2 = every other frame)
GAP_SEC = 1.5                 # time gap to split "vehicle passes"
SAVE_CROPS = True

# Nigeria plate format (your earlier assumption)
PATTERN = re.compile(r"^[A-Z]{3}[0-9]{3}[A-Z]{2}$")

def clean_text(s: str) -> str:
    s = (s or "").upper()
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s

def correct_by_position(s: str) -> str:
    """
    Force expected format positions:
    0-2 letters, 3-5 digits, 6-7 letters.
    """
    s = clean_text(s)

    digit_map = {
        "O": "0", "Q": "0", "D": "0",
        "I": "1", "L": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
        "G": "6"
    }
    letter_map = {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "6": "G",
        "8": "B"
    }

    chars = list(s[:8])
    while len(chars) < 8:
        chars.append("")

    for i in [0, 1, 2, 6, 7]:
        if chars[i] in letter_map:
            chars[i] = letter_map[chars[i]]

    for i in [3, 4, 5]:
        if chars[i] in digit_map:
            chars[i] = digit_map[chars[i]]

    return clean_text("".join(chars))

def valid_plate(s: str) -> bool:
    return bool(PATTERN.fullmatch(s))

def ocr_plate(reader, crop_bgr):
    # simple but decent preprocessing
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)

    variants = [("gray", gray)]
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu", otsu))
    _, otsu_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("otsu_inv", otsu_inv))

    best_text, best_conf, best_mode = "UNREADABLE", 0.0, "none"
    for name, img in variants:
        res = reader.readtext(img)
        if not res:
            continue
        best = max(res, key=lambda x: x[2])
        text = best[1]
        conf = float(best[2])
        text = correct_by_position(text)
        if conf > best_conf and len(text) >= 4:
            best_text, best_conf, best_mode = text, conf, name

    # strict filter to reduce junk
    if not valid_plate(best_text):
        return "", 0.0, best_mode

    return best_text, best_conf, best_mode

def weighted_score(det_conf, ocr_conf):
    return float(det_conf) * max(0.05, float(ocr_conf))

def post_final_event(event_id, timestamp, plate, frsc_result, evidence_path, gps_lat="", gps_lon=""):
    with open(evidence_path, "rb") as f:
        files = {"evidence": ("evidence.jpg", f, "image/jpeg")}
        data = {
            "event_id": event_id,
            "timestamp": timestamp,
            "plate": plate,
            "frsc_result": frsc_result,
            "latitude": gps_lat,
            "longitude": gps_lon
        }
        r = requests.post(FINAL_EVENT_URL, files=files, data=data, timeout=30)
        r.raise_for_status()
        return r.json()


def load_clip_metadata(video_path):
    candidates = [
        f"{video_path}.json",
        os.path.splitext(video_path)[0] + ".json",
    ]

    for path in candidates:
        if not os.path.exists(path):
            continue

        try:
            with open(path, "r", encoding="utf-8") as metadata_file:
                return json.load(metadata_file)
        except (OSError, ValueError):
            return {}

    return {}


def metadata_coordinate(metadata, *names):
    for name in names:
        value = metadata.get(name)
        if value not in (None, ""):
            return value
    return ""


def main():
    if not os.path.exists(VIDEO_PATH):
        raise SystemExit(f"Missing {VIDEO_PATH} in {os.getcwd()}")

    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"Missing {MODEL_PATH} in {os.getcwd()}")

    clip_metadata = load_clip_metadata(VIDEO_PATH)
    gps_lat = metadata_coordinate(clip_metadata, "latitude", "lat", "gps_lat")
    gps_lon = metadata_coordinate(clip_metadata, "longitude", "lng", "lon", "gps_lon")

    model = YOLO(MODEL_PATH)
    reader = easyocr.Reader(["en"], gpu=False)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise SystemExit("Could not open input.mp4")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(OUT_ANNOTATED_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    records = []  # (ts, frame_idx, plate, det_conf, ocr_conf, weight, bbox)
    csv_rows = []

    frame_idx = 0
    crop_idx = 0

    print("Processing video...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        # write the original frame if we're skipping analysis
        if (frame_idx % FRAME_STRIDE) != 0:
            out.write(frame)
            continue

        det = model(frame, conf=YOLO_CONF, verbose=False)[0]
        annotated = frame.copy()

        if det.boxes is not None and len(det.boxes) > 0:
            boxes = det.boxes
            best_i = int(boxes.conf.argmax().item())
            b = boxes[best_i]
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            det_conf = float(b.conf[0])

            crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.size != 0:
                plate, ocr_conf, mode = ocr_plate(reader, crop)
                if plate:
                    wscore = weighted_score(det_conf, ocr_conf)

                    # store
                    records.append((ts, frame_idx, plate, det_conf, ocr_conf, wscore, (x1, y1, x2, y2)))
                    csv_rows.append([ts, frame_idx, plate, det_conf, ocr_conf, mode, wscore])

                    # annotate
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        annotated,
                        f"{plate} (d{det_conf:.2f}, o{ocr_conf:.2f})",
                        (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        2
                    )

                    if SAVE_CROPS:
                        crop_idx += 1
                        crop_name = f"plate_{crop_idx:05d}.jpg"
                        cv2.imwrite(os.path.join(CROPS_DIR, crop_name), crop)

        out.write(annotated)

    cap.release()
    out.release()

    # Save raw detections CSV
    with open(OUT_EVENTS_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_sec", "frame_idx", "plate_text", "plate_det_conf", "ocr_conf", "ocr_mode", "weight"])
        w.writerows(csv_rows)

    if not records:
        print("No valid plates detected in video.")
        return

    # ---------------------------
    # Group into vehicle passes by time gap
    # ---------------------------
    records.sort(key=lambda x: x[0])
    events = []
    current = []
    prev_t = None

    def flush():
        nonlocal current
        if current:
            events.append(current)
            current = []

    for rec in records:
        t = rec[0]
        if prev_t is not None and (t - prev_t) > GAP_SEC:
            flush()
        current.append(rec)
        prev_t = t
    flush()

    # ---------------------------
    # Finalize each event: format-filtered + confidence-weighted vote
    # + choose best evidence frame for the winning plate
    # ---------------------------
    final_rows = []
    for idx, ev in enumerate(events, start=1):
        t_start = ev[0][0]
        t_end = ev[-1][0]

        weight_sum = defaultdict(float)
        count_sum = defaultdict(int)

        for (ts, fidx, plate, detc, ocrc, wscore, bbox) in ev:
            weight_sum[plate] += wscore
            count_sum[plate] += 1

        final_plate = max(weight_sum.items(), key=lambda x: x[1])[0]
        final_score = weight_sum[final_plate]
        final_votes = count_sum[final_plate]

        # best evidence record = max weight among records with final_plate
        best_rec = max([r for r in ev if r[2] == final_plate], key=lambda r: r[5])
        best_ts, best_fidx, _, best_det, best_ocr, best_wscore, best_bbox = best_rec

        final_rows.append({
            "event_no": idx,
            "t_start": round(t_start, 3),
            "t_end": round(t_end, 3),
            "final_plate": final_plate,
            "votes": final_votes,
            "score": round(final_score, 4),
            "best_timestamp": round(best_ts, 3),
            "best_frame_idx": best_fidx,
            "best_det_conf": round(best_det, 3),
            "best_ocr_conf": round(best_ocr, 3),
            "best_weight": round(best_wscore, 4),
            "bbox": best_bbox
        })

    # Save final CSV
    with open(OUT_FINAL_CSV, "w", newline="") as f:
        cols = list(final_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in final_rows:
            w.writerow(r)

    print(f"Finalized {len(final_rows)} event(s). Writing to dashboard...")

    # ---------------------------
    # For each finalized event:
    # 1) Extract best frame again
    # 2) Draw green plate text + bbox
    # 3) FRSC lookup
    # 4) POST to /final_event
    # ---------------------------
    cap2 = cv2.VideoCapture(VIDEO_PATH)
    if not cap2.isOpened():
        raise SystemExit("Could not reopen input.mp4 for evidence extraction.")

    for r in final_rows:
        plate = r["final_plate"]
        best_fidx = int(r["best_frame_idx"])
        x1, y1, x2, y2 = r["bbox"]

        # Seek to frame index
        cap2.set(cv2.CAP_PROP_POS_FRAMES, best_fidx - 1)
        ret, frame = cap2.read()
        if not ret:
            print("Could not read evidence frame for event", r["event_no"])
            continue

        annotated = frame.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, plate, (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        # Make event_id stable and readable
        event_id = f"vid_{r['event_no']:03d}_{plate}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        timestamp = datetime.utcnow().isoformat() + "Z"

        # Save evidence locally (temporary file)
        evidence_tmp = f"evidence_{event_id}.jpg"
        cv2.imwrite(evidence_tmp, annotated)

        # FRSC lookup (best effort)
        if lookup_plate_frsc:
            try:
                frsc = lookup_plate_frsc(plate)
            except Exception as e:
                frsc = f"(FRSC lookup error: {e})"
        else:
            frsc = "FRSC lookup unavailable: frsc_lookup.py not found"

        # POST to your dashboard server
        try:
            resp = post_final_event(
                event_id=event_id,
                timestamp=timestamp,
                plate=plate,
                frsc_result=frsc,
                evidence_path=evidence_tmp,
                gps_lat=gps_lat,
                gps_lon=gps_lon
            )
            print("Posted:", event_id, resp)
        except Exception as e:
            print("Post failed:", event_id, e)

        # cleanup temp
        try:
            os.remove(evidence_tmp)
        except:
            pass

    cap2.release()

    print("Done.")
    print("Artifacts:")
    print(" -", OUT_ANNOTATED_VIDEO)
    print(" -", OUT_EVENTS_CSV)
    print(" -", OUT_FINAL_CSV)
    print("Dashboard:", "http://94.72.102.110/")

if __name__ == "__main__":
    main()
