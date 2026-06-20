import os
import re
import cv2
import csv
import json
import argparse
import requests
import numpy as np
from datetime import datetime
from collections import defaultdict
import sys
from pathlib import Path

from ultralytics import YOLO
import easyocr
from bs4 import BeautifulSoup

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "enhanced_outputs"
VIDEO_PATH = None
MODEL_PATH = "license_plate_detector.pt"
FINAL_EVENT_URL = "http://127.0.0.1:5001/final_event"

# ---------------------------
# SETTINGS
# ---------------------------
YOLO_CONF = 0.40
FRAME_STRIDE = 2
GAP_SEC = 1.5

PATTERN = re.compile(r"^[A-Z]{3}[0-9]{3}[A-Z]{2}$")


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


def clip_event_id(metadata):
    event_id = metadata.get("event_id")
    if event_id not in (None, ""):
        return str(event_id)

    clip_file = metadata.get("clip_file")
    if clip_file not in (None, ""):
        return Path(str(clip_file)).stem

    if VIDEO_PATH:
        return Path(str(VIDEO_PATH)).stem

    return f"event_{int(datetime.utcnow().timestamp())}"


def dashboard_speed(metadata):
    if metadata.get("speed_rejected"):
        raw_speed = metadata.get("raw_speed_kmh")
        if raw_speed not in (None, ""):
            try:
                print(f"Speed rejected by Pi: {float(raw_speed):.1f} km/h ({metadata.get('speed_rejection_reason')})")
            except (TypeError, ValueError):
                print(f"Speed rejected by Pi: {raw_speed} ({metadata.get('speed_rejection_reason')})")
        return ""

    for key in ("speed_kmh", "speed"):
        value = metadata.get(key)
        if value in (None, ""):
            continue
        try:
            return f"{float(value):.1f} km/h"
        except (TypeError, ValueError):
            return str(value)

    return ""


def metadata_int(metadata, key):
    value = metadata.get(key)
    if value in (None, ""):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def line2_evidence_frame_number(metadata, fallback_frame_idx=None, offset_before=1):
    line2_frame = metadata_int(metadata, "line2_frame")
    clip_start_frame = metadata_int(metadata, "clip_start_frame")
    if line2_frame is not None and clip_start_frame is not None:
        return max(1, line2_frame - clip_start_frame + 1 - max(0, offset_before))
    if fallback_frame_idx is not None:
        return max(1, int(fallback_frame_idx))
    return 1


def draw_line2_marker(frame, metadata):
    line2_y = metadata_int(metadata, "line_2_y")
    if line2_y is None:
        return frame

    height, width = frame.shape[:2]
    line2_y = max(0, min(height - 1, line2_y))
    cv2.line(frame, (0, line2_y), (width, line2_y), (0, 0, 255), 3)
    cv2.putText(
        frame,
        "Line B / evidence moment",
        (10, max(28, line2_y - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def read_line2_evidence_frame(metadata, fallback_frame_idx=None):
    frame_number = line2_evidence_frame_number(metadata, fallback_frame_idx=fallback_frame_idx)
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number - 1))
    ret, frame = cap.read()
    cap.release()
    if ret and frame is not None:
        return draw_line2_marker(frame, metadata), frame_number

    if fallback_frame_idx is not None and fallback_frame_idx != frame_number:
        cap = cv2.VideoCapture(VIDEO_PATH)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(fallback_frame_idx) - 1))
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            return draw_line2_marker(frame, metadata), int(fallback_frame_idx)

    return None, frame_number

# ---------------------------
# FRSC LOOKUP (FULL VERSION)
# ---------------------------
FRSC_URL = "https://nvis.frsc.gov.ng/vehiclemanagement/verifyplateno"

def _compact(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s[:600]

def lookup_plate_frsc(plate: str, timeout=25) -> str:
    plate = plate.strip().upper()
    sess = requests.Session()

    try:
        r = sess.get(FRSC_URL, timeout=timeout)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "lxml")

        form = soup.find("form")
        field_name = None
        hidden = {}

        if form:
            for inp in form.find_all("input"):
                t = (inp.get("type") or "").lower()
                n = inp.get("name")
                v = inp.get("value") or ""
                if t == "hidden" and n:
                    hidden[n] = v

            for inp in form.find_all("input"):
                t = (inp.get("type") or "").lower()
                n = inp.get("name")
                if t in ("text", "search", "") and n:
                    field_name = n
                    break

        payloads = []

        if field_name:
            p = dict(hidden)
            p[field_name] = plate
            payloads.append(p)

        for k in ["plateno", "plateNo", "plate_number", "PlateNo", "plate"]:
            p = dict(hidden)
            p[k] = plate
            payloads.append(p)

        for payload in payloads:
            rp = sess.post(FRSC_URL, data=payload, timeout=timeout)

            if rp.status_code != 200:
                continue

            s2 = BeautifulSoup(rp.text, "lxml")
            txt = s2.get_text(" ", strip=True)

            up = txt.upper()
            if plate not in up and "MAKE" not in up:
                continue

            table = s2.find("table")
            if table:
                cells = [c.get_text(" ", strip=True) for c in table.find_all(["td", "th"])]
                cells = [c for c in cells if c]
                if cells:
                    return _compact(" | ".join(cells))

            return _compact(txt)

    except Exception as e:
        return f"(FRSC error: {e})"

    return ""

# ---------------------------
# OCR HELPERS
# ---------------------------
def clean_text(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())

def correct_by_position(s):
    digit_map = {"O":"0","I":"1","Z":"2","S":"5","B":"8","G":"6"}
    letter_map = {"0":"O","1":"I","2":"Z","5":"S","6":"G","8":"B"}

    s = clean_text(s)
    chars = list(s[:8])
    while len(chars) < 8:
        chars.append("")

    for i in [0,1,2,6,7]:
        if chars[i] in letter_map:
            chars[i] = letter_map[chars[i]]

    for i in [3,4,5]:
        if chars[i] in digit_map:
            chars[i] = digit_map[chars[i]]

    return clean_text("".join(chars))

def valid_plate(s):
    return bool(PATTERN.fullmatch(s))

def image_sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def unsharp_mask(gray):
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    return cv2.addWeighted(gray, 1.8, blur, -0.8, 0)


def enhance_plate_variants(crop):
    variants = []
    if crop.size == 0:
        return variants

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    for scale in (2.5, 3.5, 4.5):
        up = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        variants.append((f"gray_{scale}x", up))

        sharp = unsharp_mask(up)
        variants.append((f"sharp_{scale}x", sharp))

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(sharp)
        variants.append((f"clahe_{scale}x", clahe))

        _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append((f"otsu_{scale}x", otsu))

        adaptive = cv2.adaptiveThreshold(
            clahe,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7,
        )
        variants.append((f"adaptive_{scale}x", adaptive))

    return variants


def ocr_plate(reader, crop):
    results = ocr_plate_candidates(reader, crop)
    if not results:
        return "", 0

    best = max(results, key=lambda row: row["score"])
    if not valid_plate(best["plate"]):
        return "", 0

    return best["plate"], best["score"]


def ocr_plate_candidates(reader, crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11,17,17)
    gray = cv2.resize(gray, None, fx=2.5, fy=2.5)

    variants = [("legacy_gray", gray)]

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("legacy_otsu", otsu))

    _, otsu_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("legacy_otsu_inv", otsu_inv))
    variants.extend(enhance_plate_variants(crop))

    candidates = []
    for mode, image in variants:
        res = reader.readtext(image)
        if not res:
            continue

        for _bbox, raw_text, raw_conf in res:
            text = correct_by_position(raw_text)
            conf = float(raw_conf)
            if len(text) < 6:
                continue

            valid_bonus = 1.0 if valid_plate(text) else 0.65
            candidates.append({
                "plate": text,
                "score": conf * valid_bonus,
                "confidence": conf,
                "mode": mode,
            })

    return candidates


def enhance_detection_image(image):
    if image.size == 0:
        return image

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    return cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)


def bottom_right_roi(frame, width_ratio=0.62, height_ratio=0.62):
    height, width = frame.shape[:2]
    x1 = int(width * (1.0 - width_ratio))
    y1 = int(height * (1.0 - height_ratio))
    return frame[y1:height, x1:width], (x1, y1)


def model_boxes(model, image, conf):
    det = model(image, conf=conf, verbose=False)[0]
    if det.boxes is None or len(det.boxes) == 0:
        return []

    boxes = []
    for box in det.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        boxes.append({
            "bbox": (x1, y1, x2, y2),
            "det_conf": float(box.conf[0]),
        })
    return boxes


def detect_plate_boxes(model, frame, conf):
    attempts = []
    roi, (offset_x, offset_y) = bottom_right_roi(frame)
    attempts.append(("bottom_right", roi, offset_x, offset_y))
    attempts.append(("bottom_right_enhanced", enhance_detection_image(roi), offset_x, offset_y))
    attempts.append(("full", frame, 0, 0))
    attempts.append(("full_enhanced", enhance_detection_image(frame), 0, 0))

    for mode, image, offset_x, offset_y in attempts:
        boxes = model_boxes(model, image, conf)
        if not boxes:
            continue

        mapped = []
        for item in boxes:
            x1, y1, x2, y2 = item["bbox"]
            mapped.append({
                "bbox": (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
                "det_conf": item["det_conf"],
                "detect_mode": mode,
            })
        return mapped

    return []

# ---------------------------
# SEND EVENT
# ---------------------------
def send_event(plate, frame, review_reason=""):
    clip_metadata = load_clip_metadata(VIDEO_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_plate = re.sub(r"[^A-Z0-9_-]", "_", str(plate or "UNKNOWN").upper())
    filename = str(OUTPUT_DIR / f"evidence_{safe_plate}.jpg")
    cv2.imwrite(filename, frame)
    print("🖼️ Evidence saved:", filename)

    if not getattr(send_event, "post", False):
        return

    try:
        if str(plate).upper() == "UNREADABLE":
            frsc = review_reason or "Manual review required: plate unreadable"
            print("FRSC skipped: manual review event")
        else:
            print("🔍 Looking up FRSC...")
            frsc = lookup_plate_frsc(plate)
            print("FRSC:", frsc[:100])

        with open(filename, "rb") as f:
            files = {"evidence": ("img.jpg", f, "image/jpeg")}
            data = {
                "event_id": clip_event_id(clip_metadata),
                "timestamp": clip_metadata.get("created_at") or datetime.utcnow().isoformat(),
                "plate": plate,
                "speed": dashboard_speed(clip_metadata),
                "frsc_result": frsc,
                "latitude": metadata_coordinate(clip_metadata, "latitude", "lat", "gps_lat"),
                "longitude": metadata_coordinate(clip_metadata, "longitude", "lng", "lon", "gps_lon"),
            }

            r = requests.post(FINAL_EVENT_URL, files=files, data=data, timeout=20)
            print("📡 Dashboard:", r.status_code)

    except Exception as e:
        print("❌ Send error:", e)

    finally:
        if os.path.exists(filename):
            os.remove(filename)


def add_plate_zoom_inset(frame, bbox, plate):
    x1, y1, x2, y2 = bbox
    height, width = frame.shape[:2]
    pad_x = max(8, int((x2 - x1) * 0.8))
    pad_y = max(8, int((y2 - y1) * 1.2))
    crop_x1 = max(0, x1 - pad_x)
    crop_y1 = max(0, y1 - pad_y)
    crop_x2 = min(width, x2 + pad_x)
    crop_y2 = min(height, y2 + pad_y)
    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        return frame

    inset_width = min(max(320, width // 4), width - 40)
    inset_height = max(120, int(inset_width * crop.shape[0] / max(1, crop.shape[1])))
    inset_height = min(inset_height, height - 40)
    inset = cv2.resize(crop, (inset_width, inset_height), interpolation=cv2.INTER_CUBIC)

    margin = 20
    dest_x1 = width - inset_width - margin
    dest_y1 = margin
    dest_x2 = dest_x1 + inset_width
    dest_y2 = dest_y1 + inset_height

    cv2.rectangle(frame, (dest_x1 - 4, dest_y1 - 32), (dest_x2 + 4, dest_y2 + 4), (0, 0, 0), -1)
    cv2.rectangle(frame, (dest_x1 - 2, dest_y1 - 2), (dest_x2 + 2, dest_y2 + 2), (0, 255, 0), 2)
    frame[dest_y1:dest_y2, dest_x1:dest_x2] = inset
    cv2.putText(
        frame,
        f"PLATE ZOOM: {plate}",
        (dest_x1, dest_y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return frame


def save_debug_crops(crop, candidates, prefix):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_DIR / f"{prefix}_raw_crop.jpg"), crop)

    for index, (mode, image) in enumerate(enhance_plate_variants(crop)[:12], start=1):
        cv2.imwrite(str(OUTPUT_DIR / f"{prefix}_{index:02d}_{mode}.jpg"), image)

    with (OUTPUT_DIR / f"{prefix}_ocr_candidates.json").open("w", encoding="utf-8") as file:
        json.dump(candidates[:25], file, indent=2)

# ---------------------------
# MAIN PROCESS
# ---------------------------
def main():
    global VIDEO_PATH, MODEL_PATH, YOLO_CONF, FRAME_STRIDE

    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Video clip to process locally.")
    parser.add_argument("--model", default=str(SCRIPT_DIR / "license_plate_detector.pt"))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--conf", type=float, default=YOLO_CONF)
    parser.add_argument("--frame-stride", type=int, default=FRAME_STRIDE)
    parser.add_argument("--no-post", action="store_true", help="Process locally without posting to the dashboard.")
    parser.add_argument("--no-review-event", action="store_true", help="Do not post UNREADABLE review events when OCR fails.")
    args = parser.parse_args()

    VIDEO_PATH = args.video
    MODEL_PATH = args.model
    YOLO_CONF = args.conf
    FRAME_STRIDE = max(1, args.frame_stride)
    globals()["OUTPUT_DIR"] = Path(args.output_dir)
    send_event.post = not args.no_post

    if not os.path.exists(VIDEO_PATH):
        print("❌ Missing video:", VIDEO_PATH)
        return
    if not os.path.exists(MODEL_PATH):
        print("❌ Missing model:", MODEL_PATH)
        print("Copy license_plate_detector.pt into /Users/sypher/Desktop/PI or pass --model.")
        return

    print("🎬 Processing:", VIDEO_PATH)
    print("📦 Model:", MODEL_PATH)
    print("📁 Output:", OUTPUT_DIR)

    model = YOLO(MODEL_PATH)
    reader = easyocr.Reader(["en"], gpu=False)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("❌ Cannot open video")
        return

    clip_metadata = load_clip_metadata(VIDEO_PATH)
    records = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if frame_idx % FRAME_STRIDE != 0:
            continue

        boxes = detect_plate_boxes(model, frame, YOLO_CONF)
        if not boxes:
            continue

        for detected in boxes:
            x1, y1, x2, y2 = detected["bbox"]
            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            candidates = ocr_plate_candidates(reader, crop)
            if not candidates:
                continue

            best = max(candidates, key=lambda row: row["score"])
            plate = best["plate"]
            conf = best["score"]
            sharpness = image_sharpness(crop)
            score = conf * max(0.5, detected["det_conf"])

            if valid_plate(plate):
                print(
                    f"✅ Detected: {plate} score={score:.3f} "
                    f"ocr={conf:.3f} det={detected['det_conf']:.2f} "
                    f"detect_mode={detected['detect_mode']} ocr_mode={best['mode']} "
                    f"sharpness={sharpness:.1f}"
                )
                records.append((
                    frame_idx,
                    plate,
                    score,
                    sharpness,
                    f"{detected['detect_mode']}:{best['mode']}",
                    candidates,
                    (x1, y1, x2, y2),
                ))

    cap.release()

    if not records:
        print("❌ No plates detected; creating UNREADABLE review event")
        if not args.no_review_event:
            evidence_frame, evidence_idx = read_line2_evidence_frame(clip_metadata)
            if evidence_frame is not None:
                cv2.putText(
                    evidence_frame,
                    "PLATE: UNREADABLE",
                    (20, 46),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                print(f"Review evidence frame: {evidence_idx}")
                send_event("UNREADABLE", evidence_frame, "Manual review required: no plate detected/OCR failed")
            else:
                print("❌ Could not read review evidence frame")
        return

    # ---------------------------
    # VOTING
    # ---------------------------
    votes = defaultdict(float)

    for _, plate, conf, sharpness, _mode, _candidates, _bbox in records:
        votes[plate] += conf * (1.0 + min(sharpness, 1000.0) / 2500.0)

    final_plate = max(votes.items(), key=lambda x: x[1])[0]

    print("🏁 FINAL PLATE:", final_plate)

    best = max([r for r in records if r[1] == final_plate], key=lambda x: (x[2], x[3]))
    frame_idx, _, _, sharpness, mode, candidates, bbox = best
    print(f"🔎 Best evidence frame: {frame_idx}, mode={mode}, crop_sharpness={sharpness:.1f}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx-1)
    ret, best_frame = cap.read()
    cap.release()

    if ret:
        x1,y1,x2,y2 = bbox
        cv2.rectangle(best_frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(best_frame, final_plate, (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        save_debug_crops(best_frame[y1:y2, x1:x2], candidates, f"{final_plate}_frame{frame_idx}")

        evidence_frame, evidence_idx = read_line2_evidence_frame(clip_metadata, fallback_frame_idx=frame_idx)
        if evidence_frame is None:
            evidence_frame = best_frame
            evidence_idx = frame_idx
        cv2.putText(
            evidence_frame,
            f"PLATE: {final_plate}",
            (20, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        print(f"Line-2 evidence frame: {evidence_idx}")
        send_event(final_plate, evidence_frame)

    print("✅ Done processing")

# ---------------------------
# RUN
# ---------------------------
if __name__ == "__main__":
    main()
