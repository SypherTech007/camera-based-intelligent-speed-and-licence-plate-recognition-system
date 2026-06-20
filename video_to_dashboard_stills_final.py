#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from ultralytics import YOLO
import easyocr

try:
    from frsc_lookup import lookup_plate_frsc
except ImportError:
    lookup_plate_frsc = None


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = "license_plate_detector.pt"
VEHICLE_MODEL_PATH = "yolov8n.pt"
FINAL_EVENT_URL = "http://127.0.0.1:5001/final_event"

OUT_EVENTS_CSV = "still_plate_detections.csv"
OUT_FINAL_CSV = "still_plate_final.csv"
CROPS_DIR = "plate_crops"

YOLO_CONF = 0.15
SAVE_CROPS = True
PATTERN = re.compile(r"^[A-Z]{3}[0-9]{3}[A-Z]{2}$")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
VEHICLE_LABELS = {"car", "bus", "truck", "motorcycle", "motorbike"}


def clean_text(value):
    return re.sub(r"[^A-Z0-9]", "", (value or "").upper())


def correct_by_position(value):
    digit_map = {
        "O": "0", "Q": "0", "D": "0",
        "I": "1", "L": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
        "G": "6",
    }
    letter_map = {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "6": "G",
        "8": "B",
    }

    chars = list(clean_text(value)[:8])
    while len(chars) < 8:
        chars.append("")

    for index in [0, 1, 2, 6, 7]:
        if chars[index] in letter_map:
            chars[index] = letter_map[chars[index]]

    for index in [3, 4, 5]:
        if chars[index] in digit_map:
            chars[index] = digit_map[chars[index]]

    return clean_text("".join(chars))


def valid_plate(value):
    return bool(PATTERN.fullmatch(value))


def unsharp(gray):
    blur = cv2.GaussianBlur(gray, (0, 0), 1.1)
    return cv2.addWeighted(gray, 1.8, blur, -0.8, 0)


def ocr_variants(crop_bgr, heavy=False):
    if not heavy:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        variants = [("gray", gray)]
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(("otsu", otsu))
        variants.append(("otsu_inv", 255 - otsu))
        return variants

    variants = []
    for scale in (4, 6, 8):
        up = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 7, 45, 45)
        sharp = unsharp(gray)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(sharp)

        variants.extend([
            (f"s{scale}_gray", gray),
            (f"s{scale}_sharp", sharp),
            (f"s{scale}_clahe", clahe),
        ])

        for source_name, source in ((f"s{scale}_sharp", sharp), (f"s{scale}_clahe", clahe)):
            _, otsu = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append((f"{source_name}_otsu", otsu))
            variants.append((f"{source_name}_otsu_inv", 255 - otsu))

    return variants


def ocr_candidate_score(candidate):
    text = candidate["text"]
    length_bonus = min(len(text), 8) / 8.0
    valid_bonus = 1.0 if candidate["valid"] else 0.0
    return float(candidate["conf"]) + length_bonus + valid_bonus


def ocr_plate_candidates(reader, crop_bgr, debug_prefix=None, heavy=False):
    candidates = {}

    for mode, image in ocr_variants(crop_bgr, heavy=heavy):
        if debug_prefix:
            cv2.imwrite(f"{debug_prefix}_{mode}.jpg", image)

        try:
            results = reader.readtext(
                image,
                allowlist=OCR_ALLOWLIST,
                detail=1,
                paragraph=False,
                decoder="greedy",
                batch_size=1,
            )
        except Exception as exc:
            print(f"    OCR variant failed ({mode}): {exc}")
            continue

        for _bbox, raw_text, raw_conf in results:
            cleaned = clean_text(raw_text)
            corrected = correct_by_position(cleaned)
            for text in (corrected, cleaned):
                if len(text) < 3:
                    continue
                key = (text, mode)
                candidate = {
                    "text": text,
                    "raw_text": clean_text(raw_text),
                    "conf": float(raw_conf),
                    "mode": mode,
                    "valid": valid_plate(text),
                }
                old = candidates.get(key)
                if old is None or ocr_candidate_score(candidate) > ocr_candidate_score(old):
                    candidates[key] = candidate

    ranked = sorted(candidates.values(), key=ocr_candidate_score, reverse=True)
    return ranked


def best_ocr_candidate(candidates):
    if not candidates:
        return None
    valid = [candidate for candidate in candidates if candidate["valid"]]
    if valid:
        return max(valid, key=ocr_candidate_score)
    return max(candidates, key=ocr_candidate_score)


def weighted_score(det_conf, ocr_conf):
    return float(det_conf) * max(0.05, float(ocr_conf))


def metadata_coordinate(metadata, *names):
    for name in names:
        value = metadata.get(name)
        if value not in (None, ""):
            return value
    return ""


def load_metadata(path):
    if not path or not Path(path).exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as metadata_file:
            return json.load(metadata_file)
    except (OSError, ValueError):
        return {}


def latest_plate_json(search_dir):
    candidates = sorted(
        Path(search_dir).glob("platecam*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def images_from_metadata(meta_path):
    metadata = load_metadata(meta_path)
    base_dir = Path(meta_path).resolve().parent
    paths = []
    for name in metadata.get("image_files", []):
        path = base_dir / str(name)
        if path.exists():
            paths.append(path)
    return paths, metadata, Path(meta_path)


def resolve_inputs(inputs):
    if not inputs:
        meta_path = latest_plate_json(Path.cwd()) or latest_plate_json(SCRIPT_DIR)
        if meta_path:
            paths, metadata, resolved_meta = images_from_metadata(meta_path)
            if paths:
                return paths, metadata, resolved_meta
        images = sorted(
            [path for path in SCRIPT_DIR.glob("platecam*") if path.suffix.lower() in IMAGE_EXTENSIONS],
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )[:5]
        return sorted(images), {}, None

    image_paths = []
    metadata = {}
    metadata_path = None

    for raw in inputs:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()

        if path.is_dir():
            meta_path = latest_plate_json(path)
            if meta_path:
                paths, metadata, metadata_path = images_from_metadata(meta_path)
                image_paths.extend(paths)
            else:
                image_paths.extend(
                    sorted(child for child in path.iterdir() if child.suffix.lower() in IMAGE_EXTENSIONS)
                )
            continue

        if path.suffix.lower() == ".json":
            paths, metadata, metadata_path = images_from_metadata(path)
            image_paths.extend(paths)
            continue

        if path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(path)

    deduped = []
    seen = set()
    for path in image_paths:
        resolved = path.resolve()
        if resolved not in seen and resolved.exists():
            deduped.append(resolved)
            seen.add(resolved)

    return deduped, metadata, metadata_path


def post_final_event(event_id, timestamp, plate, frsc_result, evidence_path, gps_lat="", gps_lon=""):
    with open(evidence_path, "rb") as evidence_file:
        files = {"evidence": ("evidence.jpg", evidence_file, "image/jpeg")}
        data = {
            "event_id": event_id,
            "timestamp": timestamp,
            "plate": plate,
            "frsc_result": frsc_result,
            "latitude": gps_lat,
            "longitude": gps_lon,
        }
        response = requests.post(FINAL_EVENT_URL, files=files, data=data, timeout=30)
        response.raise_for_status()
        return response.json()


def crop_box(frame, box, pad_ratio=0.0):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    box_width = max(1, int(x2) - int(x1))
    box_height = max(1, int(y2) - int(y1))
    pad_x = int(round(box_width * pad_ratio))
    pad_y = int(round(box_height * pad_ratio))
    x1 -= pad_x
    x2 += pad_x
    y1 -= pad_y
    y2 += pad_y
    x1 = max(0, min(width - 1, int(x1)))
    x2 = max(0, min(width, int(x2)))
    y1 = max(0, min(height - 1, int(y1)))
    y2 = max(0, min(height, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def clamp_region(frame, x1, y1, x2, y2):
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, int(round(x1))))
    x2 = max(0, min(width, int(round(x2))))
    y1 = max(0, min(height - 1, int(round(y1))))
    y2 = max(0, min(height, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def vehicle_label(vehicle_model, class_id):
    names = getattr(vehicle_model, "names", {})
    if isinstance(names, dict):
        return str(names.get(class_id, class_id)).lower()
    if 0 <= class_id < len(names):
        return str(names[class_id]).lower()
    return str(class_id)


def vehicle_bottom_regions(vehicle_model, frame, image_name, crop_dir, args):
    if vehicle_model is None:
        return []

    detections = vehicle_model(frame, conf=args.vehicle_conf, verbose=False)[0]
    boxes = detections.boxes
    if boxes is None or len(boxes) == 0:
        print(f"{image_name}: no vehicle detected for zoom")
        return []

    vehicles = []
    for box in boxes:
        class_id = int(box.cls[0]) if box.cls is not None else -1
        label = vehicle_label(vehicle_model, class_id)
        if label not in VEHICLE_LABELS:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        area = max(1, (x2 - x1) * (y2 - y1))
        vehicles.append({
            "label": label,
            "conf": conf,
            "bbox": (x1, y1, x2, y2),
            "area": area,
        })

    if not vehicles:
        print(f"{image_name}: YOLO saw objects, but no car/bus/truck/motorcycle")
        return []

    vehicles.sort(key=lambda item: (item["conf"], item["area"]), reverse=True)
    regions = []
    for index, vehicle in enumerate(vehicles[:args.max_vehicles], start=1):
        x1, y1, x2, y2 = vehicle["bbox"]
        width = x2 - x1
        height = y2 - y1
        pad_x = width * args.vehicle_side_pad_ratio
        roi_x1 = x1 - pad_x
        roi_x2 = x2 + pad_x
        roi_y1 = y2 - height * args.vehicle_bottom_ratio
        roi_y2 = y2 + height * args.vehicle_bottom_extra_ratio
        region = clamp_region(frame, roi_x1, roi_y1, roi_x2, roi_y2)
        if region is None:
            continue
        rx1, ry1, rx2, ry2 = region
        roi = frame[ry1:ry2, rx1:rx2]
        region_name = f"vehicle{index}_{vehicle['label']}_bottom"
        cv2.imwrite(str(crop_dir / f"{Path(image_name).stem}_{region_name}.jpg"), roi)
        print(
            f"{image_name}: vehicle {index} {vehicle['label']} "
            f"conf={vehicle['conf']:.2f} bbox={vehicle['bbox']} "
            f"bottom_roi={(rx1, ry1, rx2, ry2)} zoom={roi.shape[1]}x{roi.shape[0]}"
        )
        regions.append({
            "name": region_name,
            "image": roi,
            "offset": (rx1, ry1),
            "vehicle_label": vehicle["label"],
            "vehicle_conf": vehicle["conf"],
            "vehicle_bbox": vehicle["bbox"],
        })

    return regions


def plate_records_from_region(plate_model, reader, full_frame, region, image_path, still_index, crop_dir, args):
    region_image = region["image"]
    offset_x, offset_y = region["offset"]
    detections = plate_model(region_image, conf=args.yolo_conf, verbose=False)[0]
    records = []
    boxes = detections.boxes
    if boxes is None or len(boxes) == 0:
        print(f"{image_path.name}: no plate box detected in {region['name']}")
        return records

    for box_index, box in enumerate(boxes, start=1):
        local_x1, local_y1, local_x2, local_y2 = map(int, box.xyxy[0].tolist())
        det_conf = float(box.conf[0])
        x1 = local_x1 + offset_x
        y1 = local_y1 + offset_y
        x2 = local_x2 + offset_x
        y2 = local_y2 + offset_y
        crop = crop_box(full_frame, (x1, y1, x2, y2), pad_ratio=args.crop_pad_ratio)
        if crop is None or crop.size == 0:
            continue

        crop_name = f"{image_path.stem}_{region['name']}_box{box_index}_det{det_conf:.2f}.jpg"
        cv2.imwrite(str(crop_dir / crop_name), crop)
        debug_prefix = (
            str(crop_dir / f"{image_path.stem}_{region['name']}_box{box_index}")
            if args.save_ocr_variants
            else None
        )
        candidates = ocr_plate_candidates(reader, crop, debug_prefix=debug_prefix, heavy=args.heavy_ocr)
        best = best_ocr_candidate(candidates)

        print(
            f"{image_path.name}: plate box {box_index} in {region['name']} "
            f"det={det_conf:.2f} bbox={(x1, y1, x2, y2)} crop={crop.shape[1]}x{crop.shape[0]}"
        )
        if candidates:
            for candidate in candidates[:args.print_candidates]:
                validity = "valid" if candidate["valid"] else "partial"
                print(
                    f"    OCR {validity}: {candidate['text']} "
                    f"conf={candidate['conf']:.2f} mode={candidate['mode']} raw={candidate['raw_text']}"
                )
        else:
            print("    OCR: no candidates")

        if best is None:
            continue

        plate = best["text"]
        ocr_conf = best["conf"]
        mode = best["mode"]
        strict_valid = bool(best["valid"])
        if not strict_valid and not args.allow_partial:
            continue

        weight = weighted_score(det_conf, ocr_conf)
        print(
            f"    SELECTED {'valid' if strict_valid else 'partial'}: {plate} "
            f"det={det_conf:.2f} ocr={ocr_conf:.2f} mode={mode} weight={weight:.3f}"
        )

        records.append({
            "still_index": still_index,
            "image_path": str(image_path),
            "image_file": image_path.name,
            "plate": plate,
            "det_conf": det_conf,
            "ocr_conf": ocr_conf,
            "ocr_mode": mode,
            "weight": weight,
            "bbox": (x1, y1, x2, y2),
            "strict_valid": strict_valid,
            "search_region": region["name"],
            "vehicle_label": region.get("vehicle_label"),
            "vehicle_conf": region.get("vehicle_conf"),
            "vehicle_bbox": region.get("vehicle_bbox"),
        })

    return records


def detect_still(plate_model, vehicle_model, reader, image_path, still_index, crop_dir, args):
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Could not read still: {image_path}")
        return [], None

    records = []
    if args.vehicle_zoom and vehicle_model is not None:
        for region in vehicle_bottom_regions(vehicle_model, frame, image_path.name, crop_dir, args):
            records.extend(plate_records_from_region(plate_model, reader, frame, region, image_path, still_index, crop_dir, args))

    if args.full_frame_fallback and not records:
        full_region = {
            "name": "full_frame",
            "image": frame,
            "offset": (0, 0),
            "vehicle_label": None,
            "vehicle_conf": None,
            "vehicle_bbox": None,
        }
        records.extend(plate_records_from_region(plate_model, reader, frame, full_region, image_path, still_index, crop_dir, args))

    return records, frame


def write_detection_csv(records):
    with open(OUT_EVENTS_CSV, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["still_index", "image_file", "search_region", "vehicle_label", "plate_text", "strict_valid", "plate_det_conf", "ocr_conf", "ocr_mode", "weight", "bbox"])
        for record in records:
            writer.writerow([
                record["still_index"],
                record["image_file"],
                record.get("search_region", ""),
                record.get("vehicle_label", ""),
                record["plate"],
                record["strict_valid"],
                round(record["det_conf"], 4),
                round(record["ocr_conf"], 4),
                record["ocr_mode"],
                round(record["weight"], 4),
                record["bbox"],
            ])


def finalize(records):
    valid_records = [record for record in records if record.get("strict_valid")]
    vote_records = valid_records or records
    weight_sum = defaultdict(float)
    count_sum = defaultdict(int)

    for record in vote_records:
        weight_sum[record["plate"]] += record["weight"]
        count_sum[record["plate"]] += 1

    final_plate = max(weight_sum.items(), key=lambda item: item[1])[0]
    best_record = max(
        [record for record in vote_records if record["plate"] == final_plate],
        key=lambda record: record["weight"],
    )
    return {
        "final_plate": final_plate,
        "votes": count_sum[final_plate],
        "score": weight_sum[final_plate],
        "best_record": best_record,
        "strict_valid": bool(valid_records),
    }


def write_final_csv(final_result):
    row = {
        "final_plate": final_result["final_plate"],
        "strict_valid": final_result["strict_valid"],
        "votes": final_result["votes"],
        "score": round(final_result["score"], 4),
        "best_still_index": final_result["best_record"]["still_index"],
        "best_image_file": final_result["best_record"]["image_file"],
        "best_det_conf": round(final_result["best_record"]["det_conf"], 4),
        "best_ocr_conf": round(final_result["best_record"]["ocr_conf"], 4),
        "best_weight": round(final_result["best_record"]["weight"], 4),
        "bbox": final_result["best_record"]["bbox"],
    }
    with open(OUT_FINAL_CSV, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def save_evidence(final_result, metadata):
    best = final_result["best_record"]
    frame = cv2.imread(best["image_path"])
    if frame is None:
        raise RuntimeError(f"Could not read evidence still: {best['image_path']}")

    x1, y1, x2, y2 = best["bbox"]
    plate = final_result["final_plate"]
    annotated = frame.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(
        annotated,
        plate,
        (x1, max(40, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3,
    )

    base_event_id = metadata.get("event_id") or Path(best["image_path"]).stem
    event_id = f"{base_event_id}_{plate}"
    evidence_path = Path(f"evidence_{event_id}.jpg")
    cv2.imwrite(str(evidence_path), annotated)
    return event_id, evidence_path


def main():
    parser = argparse.ArgumentParser(description="Detect license plates from still bursts only.")
    parser.add_argument("inputs", nargs="*", help="Still image(s), platecam JSON metadata, or a folder. Defaults to latest platecam JSON.")
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--vehicle-model", default=VEHICLE_MODEL_PATH)
    parser.add_argument("--vehicle-zoom", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vehicle-conf", type=float, default=0.25)
    parser.add_argument("--max-vehicles", type=int, default=2)
    parser.add_argument("--vehicle-bottom-ratio", type=float, default=0.62)
    parser.add_argument("--vehicle-bottom-extra-ratio", type=float, default=0.03)
    parser.add_argument("--vehicle-side-pad-ratio", type=float, default=0.08)
    parser.add_argument("--full-frame-fallback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--yolo-conf", type=float, default=YOLO_CONF)
    parser.add_argument("--crop-pad-ratio", type=float, default=0.45)
    parser.add_argument("--print-candidates", type=int, default=5)
    parser.add_argument("--allow-partial", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--heavy-ocr", action="store_true", help="Try many OCR preprocessing variants. Slower on CPU.")
    parser.add_argument("--save-ocr-variants", action="store_true")
    parser.add_argument("--post-invalid", action="store_true", help="Allow posting partial/non-format plate reads.")
    parser.add_argument("--no-post", action="store_true", help="Detect and write evidence locally without posting to the dashboard.")
    args = parser.parse_args()

    image_paths, metadata, metadata_path = resolve_inputs(args.inputs)
    if not image_paths:
        raise SystemExit("No still images found. Pass image paths, a platecam JSON file, or a folder.")

    if not os.path.exists(args.model):
        raise SystemExit(f"Missing model: {args.model}")

    Path(CROPS_DIR).mkdir(exist_ok=True)
    print("Processing still burst:")
    if metadata_path:
        print(f"Metadata: {metadata_path}")
    for path in image_paths:
        print(f" - {path}")

    plate_model = YOLO(args.model)
    vehicle_model = None
    if args.vehicle_zoom:
        if os.path.exists(args.vehicle_model):
            vehicle_model = YOLO(args.vehicle_model)
        else:
            print(f"Vehicle zoom disabled: missing vehicle model {args.vehicle_model}")
    reader = easyocr.Reader(["en"], gpu=False)

    all_records = []
    for index, image_path in enumerate(image_paths, start=1):
        records, _frame = detect_still(plate_model, vehicle_model, reader, image_path, index, Path(CROPS_DIR), args)
        all_records.extend(records)

    write_detection_csv(all_records)
    if not all_records:
        print("No valid plates detected in stills.")
        print("Artifacts:")
        print(" -", OUT_EVENTS_CSV)
        return

    final_result = finalize(all_records)
    write_final_csv(final_result)
    event_id, evidence_path = save_evidence(final_result, metadata)

    print("FINAL PLATE:", final_result["final_plate"])
    print("Strict valid plate:", final_result["strict_valid"])
    print("Votes:", final_result["votes"])
    print("Score:", round(final_result["score"], 4))
    print("Evidence:", evidence_path)

    if args.no_post:
        print("Dashboard post skipped because --no-post was used.")
    elif not final_result["strict_valid"] and not args.post_invalid:
        print("Dashboard post skipped because final plate is partial/non-format. Use --post-invalid to override.")
    else:
        plate = final_result["final_plate"]
        if lookup_plate_frsc:
            try:
                frsc = lookup_plate_frsc(plate)
            except Exception as exc:
                frsc = f"(FRSC lookup error: {exc})"
        else:
            frsc = "FRSC lookup unavailable: frsc_lookup.py not found"

        try:
            response = post_final_event(
                event_id=event_id,
                timestamp=datetime.utcnow().isoformat() + "Z",
                plate=plate,
                frsc_result=frsc,
                evidence_path=evidence_path,
                gps_lat=metadata_coordinate(metadata, "latitude", "lat", "gps_lat"),
                gps_lon=metadata_coordinate(metadata, "longitude", "lng", "lon", "gps_lon"),
            )
            print("Posted:", event_id, response)
        except Exception as exc:
            print("Post failed:", event_id, exc)

    print("Artifacts:")
    print(" -", OUT_EVENTS_CSV)
    print(" -", OUT_FINAL_CSV)


if __name__ == "__main__":
    main()
