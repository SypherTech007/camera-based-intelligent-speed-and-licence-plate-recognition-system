import argparse
import json
import os
import select
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify


VPS_IP = "94.72.102.110"
VPS_USER = "root"
VPS_DIR = "/root/traffic_server/incoming_videos"
MAC_BACKUP_USER = "sypher"
MAC_BACKUP_HOST = "100.106.23.11"
MAC_BACKUP_PORT = 2222
MAC_BACKUP_DIR = "~/Desktop/PI"

LINES_FILE = "lines.json"
QUEUE_DIR = "video_queue"
SENT_DIR = "sent_videos"
WINDOW_NAME = "Motion Clip Sender"
DEFAULT_VEHICLE_MODEL = "models/MobileNetSSD_deploy.caffemodel"
DEFAULT_VEHICLE_CONFIG = "models/MobileNetSSD_deploy.prototxt"
MOBILENET_SSD_CLASSES = (
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)
VEHICLE_CLASS_NAMES = {"bicycle", "bus", "car", "motorbike", "train"}


class LiveStream:
    def __init__(self):
        self.condition = threading.Condition()
        self.jpeg = None
        self.frame_id = 0
        self.last_update = 0.0
        self.status = {
            "frames": 0,
            "source": "",
            "updated_at": None,
        }

    def update(self, frame, source, max_fps):
        now = time.monotonic()
        min_interval = 1.0 / max(1.0, float(max_fps))
        if now - self.last_update < min_interval:
            return

        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return

        with self.condition:
            self.jpeg = buffer.tobytes()
            self.frame_id += 1
            self.last_update = now
            self.status = {
                "frames": self.frame_id,
                "source": source_label(source),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            self.condition.notify_all()

    def frames(self):
        last_seen = -1

        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.jpeg is not None and self.frame_id != last_seen,
                    timeout=5,
                )
                jpeg = self.jpeg
                last_seen = self.frame_id

            if jpeg is None:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                jpeg +
                b"\r\n"
            )

    def snapshot(self):
        with self.condition:
            return self.jpeg


live_stream = LiveStream()
app = Flask(__name__)
gps_reader = None
active_transfer_paths = set()
active_transfer_lock = threading.Lock()
transfer_threads = []


@app.route("/")
def index():
    return (
        "Pi motion sender is running. "
        "Use /video_feed for MJPEG stream, /snapshot.jpg for one frame, /status for health."
    )


@app.route("/video_feed")
def video_feed():
    return Response(
        live_stream.frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/snapshot.jpg")
def snapshot():
    jpeg = live_stream.snapshot()
    if jpeg is None:
        return Response("No frame available yet\n", status=503, mimetype="text/plain")
    return Response(jpeg, mimetype="image/jpeg")


@app.route("/status")
def status():
    with live_stream.condition:
        payload = dict(live_stream.status)
    payload["ok"] = payload["frames"] > 0
    return jsonify(payload)


def parse_source(value):
    if value is None:
        return 0

    try:
        return int(value)
    except ValueError:
        return value


def source_label(source):
    return f"camera:{source}" if isinstance(source, int) else str(source)


def has_gui_display():
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    return True


def load_lines(path):
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    line_a = data.get("line_1_y", data.get("LINE_A"))
    line_b = data.get("line_2_y", data.get("LINE_B"))

    if line_a is None or line_b is None:
        raise ValueError(f"{path} must contain LINE_A/LINE_B or line_1_y/line_2_y")

    return {
        "line_a": int(line_a),
        "line_b": int(line_b),
        "distance_metres": float(data.get("distance_metres", 10.0)),
        "raw": data,
    }


def apply_line_order(lines, order):
    line_values = sorted([lines["line_a"], lines["line_b"]])

    if order == "file":
        return lines

    if order == "far-to-near":
        ordered_a, ordered_b = line_values[0], line_values[1]
    elif order == "near-to-far":
        ordered_a, ordered_b = line_values[1], line_values[0]
    else:
        raise ValueError(f"Unknown line order: {order}")

    if lines["line_a"] != ordered_a or lines["line_b"] != ordered_b:
        print(
            "Line order normalized: "
            f"Line 1 {lines['line_a']} -> {ordered_a}, "
            f"Line 2 {lines['line_b']} -> {ordered_b}"
        )

    normalized = dict(lines)
    normalized["line_a"] = ordered_a
    normalized["line_b"] = ordered_b
    return normalized


def scale_lines_to_frame(lines, frame_width, frame_height):
    raw = lines.get("raw", {})
    calibration_height = raw.get("frame_height")
    calibration_width = raw.get("frame_width")

    if not calibration_height:
        return lines

    try:
        calibration_height = float(calibration_height)
    except (TypeError, ValueError):
        return lines

    if calibration_height <= 0 or int(calibration_height) == int(frame_height):
        return lines

    scale_y = float(frame_height) / calibration_height
    scaled = dict(lines)
    scaled["line_a"] = int(round(lines["line_a"] * scale_y))
    scaled["line_b"] = int(round(lines["line_b"] * scale_y))
    scaled["line_a"] = max(0, min(int(frame_height) - 1, scaled["line_a"]))
    scaled["line_b"] = max(0, min(int(frame_height) - 1, scaled["line_b"]))

    size_note = f"{int(calibration_height)}px -> {int(frame_height)}px"
    if calibration_width:
        size_note = f"{calibration_width}x{int(calibration_height)} -> {frame_width}x{frame_height}"

    print(
        "Scaled calibrated lines for current camera frame: "
        f"Line 1 {lines['line_a']} -> {scaled['line_a']}, "
        f"Line 2 {lines['line_b']} -> {scaled['line_b']} "
        f"({size_note})"
    )
    return scaled


def scale_lines(lines, scale):
    if abs(scale - 1.0) < 0.001:
        return lines

    scaled = dict(lines)
    scaled["line_a"] = int(round(lines["line_a"] * scale))
    scaled["line_b"] = int(round(lines["line_b"] * scale))
    return scaled


def scale_box(box, scale):
    if box is None or abs(scale - 1.0) < 0.001:
        return box

    x, y, width, height = box
    return (
        int(round(x * scale)),
        int(round(y * scale)),
        int(round(width * scale)),
        int(round(height * scale)),
    )


def scale_boxes(boxes, scale):
    if abs(scale - 1.0) < 0.001:
        return boxes

    return [scale_box(box, scale) for box in boxes]


def open_capture(source, args):
    if isinstance(source, int):
        return cv2.VideoCapture(source, cv2.CAP_V4L2)

    return cv2.VideoCapture(source)


def v4l2_device_for_source(source):
    if isinstance(source, int):
        return f"/dev/video{source}"

    if isinstance(source, str) and source.startswith("/dev/video"):
        return source

    return None


def parse_camera_controls(value):
    controls = {}
    if not value:
        return controls

    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Camera control must be name=value: {item}")
        name, raw_value = item.split("=", 1)
        controls[name.strip()] = raw_value.strip()

    return controls


def apply_v4l2_controls(source, args):
    device = v4l2_device_for_source(source)
    if not device:
        return

    controls = parse_camera_controls(args.camera_controls)
    if args.exposure_time is not None:
        controls["auto_exposure"] = "1"
        controls["exposure_time_absolute"] = str(args.exposure_time)
    if args.gain is not None:
        controls["gain"] = str(args.gain)

    if not controls:
        return

    control_arg = ",".join(f"{name}={value}" for name, value in controls.items())
    command = ["v4l2-ctl", "-d", device, f"--set-ctrl={control_arg}"]
    try:
        subprocess.run(command, check=True)
        print(f"Applied camera controls on {device}: {control_arg}")
    except FileNotFoundError:
        print("v4l2-ctl is not installed; skipping camera controls.")
    except subprocess.CalledProcessError as exc:
        print(f"Could not apply camera controls on {device}: {exc}")


def ensure_camera_settings(cap, args):
    if args.camera_fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.camera_fourcc))
    if args.camera_width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    if args.camera_height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    if args.camera_fps:
        cap.set(cv2.CAP_PROP_FPS, args.camera_fps)


def describe_capture(cap):
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc_value = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_value >> 8 * index) & 0xFF) for index in range(4))
    print(f"Capture mode: {width:.0f}x{height:.0f} @ {fps:.1f} fps fourcc={fourcc!r}")


def get_capture_fps(cap, args):
    if args.fps:
        return float(args.fps)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps and fps > 1:
        return float(fps)

    return 20.0


def make_processing_frame(frame, process_scale):
    if process_scale >= 0.999:
        return frame

    return cv2.resize(
        frame,
        None,
        fx=process_scale,
        fy=process_scale,
        interpolation=cv2.INTER_AREA,
    )


def probe_camera_fps(cap, first_frame, source, subtractor, args):
    if args.fps or not isinstance(source, int) or args.fps_probe_seconds <= 0:
        return get_capture_fps(cap, args), first_frame, 0

    frames = 0
    frame = first_frame
    start = time.monotonic()
    deadline = start + args.fps_probe_seconds

    while time.monotonic() < deadline:
        live_stream.update(frame, source, args.stream_fps)
        subtractor.apply(
            make_processing_frame(frame, max(0.1, min(1.0, args.process_scale))),
            learningRate=args.learning_rate,
        )
        frames += 1

        ok, next_frame = cap.read()
        if not ok:
            break
        frame = next_frame

    elapsed = time.monotonic() - start
    measured_fps = frames / elapsed if elapsed > 0 and frames > 1 else None
    nominal_fps = get_capture_fps(cap, args)

    if measured_fps and measured_fps > 1:
        print(f"Measured camera FPS: {measured_fps:.1f} (driver reported {nominal_fps:.1f})")
        return measured_fps, frame, frames

    return nominal_fps, frame, frames


def box_intersects_line(box, line_y, margin):
    _x, y, _w, h = box
    return y - margin <= line_y <= y + h + margin


def box_overlaps_band(box, top, bottom):
    _x, y, _w, h = box
    return y + h >= top and y <= bottom


def union_boxes(boxes):
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    return left, top, right - left, bottom - top


def leading_edge(box, direction):
    _x, y, _w, h = box
    return y + h if direction > 0 else y


def edge_crossed_line(previous_edge, current_edge, line_y, direction, margin):
    if previous_edge is None:
        return False

    if direction > 0:
        return previous_edge < line_y - margin and current_edge >= line_y - margin

    return previous_edge > line_y + margin and current_edge <= line_y + margin


def edge_past_line(edge, line_y, direction, margin):
    if edge is None:
        return False

    if direction > 0:
        return edge >= line_y + margin

    return edge <= line_y - margin


def trailing_edge_crossed_line(box, line_y, direction, vehicle_extent, margin):
    _x, y, _w, h = box
    extent = max(vehicle_extent, h)

    if direction > 0:
        leading = y + h
        trailing = leading - extent
        return trailing > line_y + margin

    leading = y
    trailing = leading + extent
    return trailing < line_y - margin


def detect_motion(frame, subtractor, args, band_top, band_bottom):
    mask = subtractor.apply(frame, learningRate=args.learning_rate)
    _, mask = cv2.threshold(mask, args.mask_threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)

    contours, _hierarchy = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < args.min_contour_area:
            continue

        box = cv2.boundingRect(contour)
        _x, _y, width, height = box
        if width < args.min_box_width or height < args.min_box_height:
            continue
        if not box_overlaps_band(box, band_top, band_bottom):
            continue

        boxes.append(box)

    if not boxes:
        return [], None, mask

    if args.box_mode == "largest":
        motion_box = max(boxes, key=lambda box: box[2] * box[3])
    else:
        motion_box = union_boxes(boxes)

    return boxes, motion_box, mask


def motion_box_is_vehicle_like(box, frame_shape, args):
    x, _y, width, height = box
    frame_height, frame_width = frame_shape[:2]
    area_ratio = (width * height) / max(1, frame_width * frame_height)
    aspect_ratio = width / max(1, height)

    if area_ratio < args.min_vehicle_area_ratio:
        return False
    if aspect_ratio < args.min_vehicle_aspect:
        return False
    if width < frame_width * args.min_vehicle_width_ratio:
        return False
    if x + width < frame_width * args.vehicle_roi_left:
        return False
    if x > frame_width * args.vehicle_roi_right:
        return False

    return True


def expand_box(box, frame_shape, scale):
    x, y, width, height = box
    frame_height, frame_width = frame_shape[:2]
    pad_x = int(width * scale)
    pad_y = int(height * scale)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_width, x + width + pad_x)
    y2 = min(frame_height, y + height + pad_y)
    return x1, y1, x2, y2


class VehicleDetector:
    def __init__(self, args):
        self.mode = args.vehicle_detector
        self.net = None
        self.last_frame = -10**9
        self.last_result = False
        self.last_label = ""

        if self.mode != "opencv-dnn":
            return

        model_path = Path(args.vehicle_model)
        config_path = Path(args.vehicle_config)
        if not model_path.exists() or not config_path.exists():
            print(
                "Vehicle detector model/config not found; falling back to motion shape checks. "
                f"Expected {model_path} and {config_path}"
            )
            self.mode = "shape"
            return

        try:
            self.net = cv2.dnn.readNetFromCaffe(str(config_path), str(model_path))
            print(f"Vehicle detector enabled: OpenCV DNN ({model_path})")
        except cv2.error as exc:
            print(f"Could not load vehicle detector; falling back to motion shape checks: {exc}")
            self.mode = "shape"

    def confirm(self, frame, motion_box, frame_index, args):
        if motion_box is None:
            return False

        if self.mode == "none":
            return True

        if not motion_box_is_vehicle_like(motion_box, frame.shape, args):
            return False

        if self.mode != "opencv-dnn" or self.net is None:
            return True

        if frame_index - self.last_frame <= args.vehicle_dnn_cache_frames:
            return self.last_result

        self.last_frame = frame_index
        self.last_result = False
        self.last_label = ""

        x1, y1, x2, y2 = expand_box(motion_box, frame.shape, args.vehicle_crop_padding)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False

        blob = cv2.dnn.blobFromImage(
            cv2.resize(crop, (300, 300)),
            0.007843,
            (300, 300),
            127.5,
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        best_label = ""
        best_conf = 0.0
        for index in range(detections.shape[2]):
            confidence = float(detections[0, 0, index, 2])
            if confidence < args.vehicle_dnn_confidence:
                continue

            class_id = int(detections[0, 0, index, 1])
            if class_id < 0 or class_id >= len(MOBILENET_SSD_CLASSES):
                continue

            label = MOBILENET_SSD_CLASSES[class_id]
            if label not in VEHICLE_CLASS_NAMES:
                continue

            if confidence > best_conf:
                best_conf = confidence
                best_label = label

        if best_label:
            self.last_result = True
            self.last_label = best_label
            print(f"Vehicle confirmed near Line 1: {best_label} ({best_conf:.2f})")

        return self.last_result


def draw_overlay(frame, lines, boxes, motion_box, state, speed_kmh):
    display = frame.copy()
    line_a = lines["line_a"]
    line_b = lines["line_b"]

    cv2.line(display, (0, line_a), (display.shape[1], line_a), (0, 255, 0), 2)
    cv2.line(display, (0, line_b), (display.shape[1], line_b), (0, 0, 255), 2)

    for box in boxes:
        x, y, width, height = box
        cv2.rectangle(display, (x, y), (x + width, y + height), (255, 180, 0), 1)

    if motion_box:
        x, y, width, height = motion_box
        cv2.rectangle(display, (x, y), (x + width, y + height), (255, 255, 255), 2)

    status_text = f"{state}"
    if speed_kmh is not None:
        status_text += f" | {speed_kmh:.1f} km/h"

    cv2.rectangle(display, (0, 0), (display.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(
        display,
        status_text,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return display


def output_extension_for_fourcc(fourcc_name):
    if fourcc_name.upper() in {"MJPG", "XVID"}:
        return ".avi"

    return ".mp4"


def queued_video_paths(queue_dir):
    paths = []
    for pattern in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        paths.extend(queue_dir.glob(pattern))

    return sorted(set(paths))


def make_clip_paths(queue_dir, source, args):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    if isinstance(source, int):
        source_name = f"camera{source}"
    else:
        source_name = Path(str(source)).stem or "video"

    safe_source = "".join(
        char if char.isalnum() or char in ("-", "_") else "_" for char in source_name
    )
    clip_path = queue_dir / f"{safe_source}_{timestamp}{output_extension_for_fourcc(args.fourcc)}"
    return clip_path, clip_path.with_suffix(".json")


def open_writer(path, fps, size, fourcc_name, writer_quality):
    fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)

    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")

    if writer_quality is not None:
        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, float(writer_quality))

    return writer


def seconds_for_frame(frame_number, fps):
    return max(0.0, (frame_number - 1) / fps)


def nmea_coordinate(value, hemisphere):
    if not value or not hemisphere:
        return None

    try:
        raw = float(value)
    except ValueError:
        return None

    degrees = int(raw / 100)
    minutes = raw - (degrees * 100)
    coordinate = degrees + minutes / 60.0

    if hemisphere in ("S", "W"):
        coordinate *= -1

    return coordinate


def parse_nmea_time(date_value, time_value):
    if not date_value or not time_value or len(date_value) < 6 or len(time_value) < 6:
        return None

    try:
        day = int(date_value[0:2])
        month = int(date_value[2:4])
        year = 2000 + int(date_value[4:6])
        hour = int(time_value[0:2])
        minute = int(time_value[2:4])
        second = int(float(time_value[4:]))
        return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).isoformat()
    except ValueError:
        return None


def parse_nmea_sentence(line):
    line = line.strip()
    if not line.startswith("$"):
        return None

    body = line[1:].split("*", 1)[0]
    parts = body.split(",")
    sentence = parts[0]

    if sentence.endswith("RMC") and len(parts) >= 10:
        if parts[2] != "A":
            return {"gps_fix": False, "gps_sentence": sentence}

        latitude = nmea_coordinate(parts[3], parts[4])
        longitude = nmea_coordinate(parts[5], parts[6])
        if latitude is None or longitude is None:
            return None

        return {
            "gps_fix": True,
            "gps_sentence": sentence,
            "latitude": latitude,
            "longitude": longitude,
            "gps_time": parse_nmea_time(parts[9], parts[1]),
        }

    if sentence.endswith("GGA") and len(parts) >= 7:
        fix_quality = int(parts[6] or "0")
        if fix_quality <= 0:
            return {"gps_fix": False, "gps_sentence": sentence}

        latitude = nmea_coordinate(parts[2], parts[3])
        longitude = nmea_coordinate(parts[4], parts[5])
        if latitude is None or longitude is None:
            return None

        return {
            "gps_fix": True,
            "gps_sentence": sentence,
            "latitude": latitude,
            "longitude": longitude,
            "gps_quality": fix_quality,
            "gps_satellites": int(parts[7] or "0") if len(parts) > 7 else None,
        }

    return None


def parse_sim7600_cgpsinfo(text):
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line.startswith("+CGPSINFO:"):
            continue

        payload = line.split(":", 1)[1].strip()
        parts = [part.strip() for part in payload.split(",")]
        if len(parts) < 6 or not parts[0] or not parts[2]:
            return {"gps_fix": False, "gps_source": "sim7600", "gps_sentence": "CGPSINFO"}

        latitude = nmea_coordinate(parts[0], parts[1])
        longitude = nmea_coordinate(parts[2], parts[3])
        if latitude is None or longitude is None:
            return {"gps_fix": False, "gps_source": "sim7600", "gps_sentence": "CGPSINFO"}

        return {
            "gps_fix": True,
            "gps_source": "sim7600",
            "gps_sentence": "CGPSINFO",
            "latitude": latitude,
            "longitude": longitude,
            "gps_time": parse_nmea_time(parts[4], parts[5]),
            "gps_altitude_metres": float(parts[6]) if len(parts) > 6 and parts[6] else None,
            "gps_speed_knots": float(parts[7]) if len(parts) > 7 and parts[7] else None,
            "gps_course_degrees": float(parts[8]) if len(parts) > 8 and parts[8] else None,
        }

    return None


def serial_command(port, command, baud=115200, wait_seconds=2):
    subprocess.run(
        ["stty", "-F", port, str(baud), "raw", "-echo", "-echoe", "-echok"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    fd = os.open(port, os.O_RDWR | os.O_NONBLOCK)
    try:
        os.write(fd, (command + "\r").encode("ascii"))
        deadline = time.time() + wait_seconds
        data = b""

        while time.time() < deadline:
            readable, _writable, _error = select.select([fd], [], [], 0.2)
            if not readable:
                continue

            try:
                data += os.read(fd, 4096)
            except BlockingIOError:
                pass

        return data.decode("ascii", errors="replace")
    finally:
        os.close(fd)


def sim7600_at_port_responds(port):
    if not Path(port).exists():
        return False

    try:
        response = serial_command(port, "AT", wait_seconds=1)
    except OSError:
        return False

    return "OK" in response


class GpsReader:
    def __init__(self, device, baud, enabled=True):
        self.device = device
        self.baud = baud
        self.enabled = enabled
        self.lock = threading.Lock()
        self.latest = None
        self.thread = None

    def start(self):
        if not self.enabled:
            return

        self.device = resolve_gps_device(self.device)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        print(f"GPS reader watching {self.device} at {self.baud} baud")

    def run(self):
        if not Path(self.device).exists():
            print(f"GPS device not found: {self.device}")
            return

        subprocess.run(
            ["stty", "-F", self.device, str(self.baud), "raw", "-echo"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        while True:
            try:
                with open(self.device, "r", encoding="ascii", errors="ignore") as gps_file:
                    for line in gps_file:
                        parsed = parse_nmea_sentence(line)
                        if not parsed:
                            continue

                        parsed["gps_read_at"] = datetime.now(timezone.utc).isoformat()
                        with self.lock:
                            if parsed.get("gps_fix"):
                                self.latest = parsed
            except OSError as exc:
                print(f"GPS read error: {exc}")
                time.sleep(5)

    def snapshot(self):
        with self.lock:
            if not self.latest:
                return {
                    "gps_fix": False,
                    "gps_device": self.device,
                }

            data = dict(self.latest)
            data["gps_device"] = self.device
            return data


class Sim7600GpsReader:
    def __init__(self, port, enabled=True):
        self.port = port
        self.enabled = enabled
        self.lock = threading.Lock()
        self.latest = None
        self.thread = None

    def start(self):
        if not self.enabled:
            return

        self.port = resolve_sim7600_at_port(self.port)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        print(f"SIM7600 GPS reader watching {self.port}")

    def run(self):
        if not self.port or not Path(self.port).exists():
            print(f"SIM7600 AT port not found: {self.port}")
            return

        initialized = False

        while True:
            try:
                if not initialized:
                    serial_command(self.port, "ATE0", wait_seconds=1)
                    serial_command(self.port, "AT+CGPS=1", wait_seconds=2)
                    initialized = True

                response = serial_command(self.port, "AT+CGPSINFO", wait_seconds=2)
                parsed = parse_sim7600_cgpsinfo(response)

                if parsed and parsed.get("gps_fix"):
                    parsed["gps_read_at"] = datetime.now(timezone.utc).isoformat()
                    parsed["gps_device"] = self.port
                    with self.lock:
                        self.latest = parsed
                elif parsed:
                    with self.lock:
                        if self.latest is None:
                            self.latest = {
                                "gps_fix": False,
                                "gps_source": "sim7600",
                                "gps_device": self.port,
                                "gps_read_at": datetime.now(timezone.utc).isoformat(),
                            }
            except OSError as exc:
                initialized = False
                print(f"SIM7600 GPS read error: {exc}")
                time.sleep(5)
                continue

            time.sleep(5)

    def snapshot(self):
        with self.lock:
            if not self.latest:
                return {
                    "gps_fix": False,
                    "gps_source": "sim7600",
                    "gps_device": self.port,
                }

            return dict(self.latest)


def resolve_gps_device(device):
    if device and device != "auto":
        return device

    candidates = [
        "/dev/ttyUSB1",
        "/dev/ttyUSB0",
        "/dev/ttyACM0",
        "/dev/serial0",
        "/dev/ttyAMA0",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            return candidate

    return candidates[0]


def resolve_sim7600_at_port(port):
    if port and port != "auto":
        return port

    candidates = ["/dev/ttyUSB3", "/dev/ttyUSB2", "/dev/ttyUSB1", "/dev/ttyUSB4", "/dev/ttyUSB0"]
    for candidate in candidates:
        if sim7600_at_port_responds(candidate):
            return candidate

    return candidates[0]


def build_gps_reader(args):
    if args.no_gps:
        return None

    if args.gps_mode == "nmea":
        return GpsReader(args.gps_device, args.gps_baud)

    if args.gps_mode == "sim7600":
        return Sim7600GpsReader(args.gps_at_port)

    sim7600_port = resolve_sim7600_at_port(args.gps_at_port)
    if sim7600_at_port_responds(sim7600_port):
        return Sim7600GpsReader(sim7600_port)

    return GpsReader(args.gps_device, args.gps_baud)


def write_metadata(meta_path, args, source, lines, event):
    event_id = event.get("event_id") or event["clip_path"].stem
    line1_time = seconds_for_frame(event["line1_frame"], event["fps"])
    line2_time = (
        seconds_for_frame(event["line2_frame"], event["fps"])
        if event["line2_frame"] is not None
        else None
    )
    travel_time = (
        line2_time - line1_time
        if line2_time is not None and line2_time > line1_time
        else None
    )
    speed_mps = (
        lines["distance_metres"] / travel_time if travel_time and travel_time > 0 else None
    )
    raw_speed_kmh = speed_mps * 3.6 if speed_mps is not None else None
    speed_rejected = (
        raw_speed_kmh is not None
        and args.max_valid_speed_kmh is not None
        and raw_speed_kmh > args.max_valid_speed_kmh
    )
    speed_kmh = None if speed_rejected else raw_speed_kmh
    speed_rejection_reason = None
    if speed_rejected:
        speed_rejection_reason = (
            f"speed_above_{args.max_valid_speed_kmh:g}_kmh"
        )

    payload = {
        "event_id": event_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": source_label(source),
        "clip_file": event["clip_path"].name,
        "lines_file": str(args.lines),
        "line_1_y": lines["line_a"],
        "line_2_y": lines["line_b"],
        "distance_metres": lines["distance_metres"],
        "direction": "down" if event["direction"] > 0 else "up",
        "fps": event["fps"],
        "clip_start_frame": event["clip_start_frame"],
        "line1_frame": event["line1_frame"],
        "line2_frame": event["line2_frame"],
        "clip_end_frame": event["clip_end_frame"],
        "line1_time_seconds": line1_time,
        "line2_time_seconds": line2_time,
        "travel_time_seconds": travel_time,
        "speed_mps": speed_mps,
        "speed_kmh": speed_kmh,
        "raw_speed_kmh": raw_speed_kmh,
        "speed_rejected": speed_rejected,
        "speed_rejection_reason": speed_rejection_reason,
        "max_valid_speed_kmh": args.max_valid_speed_kmh,
        "vehicle_extent_pixels": event.get("vehicle_extent_pixels"),
        "stop_reason": event["stop_reason"],
    }

    if gps_reader is not None:
        payload.update(gps_reader.snapshot())

    with meta_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")

    return payload


def run_upload_command(command, timeout):
    try:
        result = subprocess.run(command, check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False

    return result.returncode == 0


def remote_shell_quote(value):
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


def upload_file(local_path, args):
    if local_path.stat().st_size <= 0:
        print(f"Refusing to upload empty file: {local_path}")
        return False

    remote_dir = args.vps_dir.rstrip("/")
    remote_name = local_path.name
    remote_tmp_name = f".{remote_name}.part"
    remote_tmp = f"{remote_dir}/{remote_tmp_name}"
    remote_final = f"{remote_dir}/{remote_name}"
    ssh_target = f"{args.vps_user}@{args.vps_ip}"

    mkdir_ok = run_upload_command(
        ["ssh", ssh_target, f"mkdir -p {remote_shell_quote(remote_dir)}"],
        args.upload_timeout,
    )
    if not mkdir_ok:
        return False

    uploaded = run_upload_command(
        ["scp", str(local_path), f"{ssh_target}:{remote_tmp}"],
        args.upload_timeout,
    )
    if not uploaded:
        return False

    expected_size = local_path.stat().st_size
    verify_command = (
        f"test $(stat -c %s {remote_shell_quote(remote_tmp)}) -eq {expected_size} "
        f"&& mv -f {remote_shell_quote(remote_tmp)} {remote_shell_quote(remote_final)}"
    )
    return run_upload_command(["ssh", ssh_target, verify_command], args.upload_timeout)


def move_to_sent(paths, sent_dir):
    sent_dir.mkdir(parents=True, exist_ok=True)

    moved = []
    for path in paths:
        if not path.exists():
            continue

        destination = sent_dir / path.name
        shutil.move(str(path), destination)
        moved.append(destination)

    return moved


def run_command_capture(command, timeout):
    try:
        result = subprocess.run(
            command,
            check=False,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.TimeoutExpired as exc:
        detail = f"timed out after {timeout}s"
        if exc.stdout:
            detail += f"\nstdout: {exc.stdout}"
        if exc.stderr:
            detail += f"\nstderr: {exc.stderr}"
        return False, detail

    output = "\n".join(part for part in (result.stdout, result.stderr) if part)
    return result.returncode == 0, output.strip()


def copy_pair_to_mac(clip_path, meta_path, args):
    if args.no_mac_copy:
        return False

    target = f"{args.mac_user}@{args.mac_host}"
    mkdir_command = [
        "ssh",
        "-p",
        str(args.mac_port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=6",
        target,
        f"mkdir -p {remote_shell_quote(args.mac_dir)}",
    ]
    copy_command = [
        "scp",
        "-C",
        "-P",
        str(args.mac_port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=6",
        "-o",
        "IPQoS=throughput",
        str(clip_path),
        str(meta_path),
        f"{target}:{args.mac_dir.rstrip('/')}/",
    ]

    for attempt in range(1, args.mac_attempts + 1):
        print(f"Copying clip to Mac (attempt {attempt}/{args.mac_attempts})")

        mkdir_ok, mkdir_detail = run_command_capture(mkdir_command, args.mac_timeout)
        if not mkdir_ok:
            print("Mac copy skipped: could not create/access destination folder")
            if mkdir_detail:
                print(f"Mac copy detail: {mkdir_detail}")
        else:
            copy_ok, copy_detail = run_command_capture(copy_command, args.mac_timeout)
            if copy_ok:
                print(f"Copied clip to Mac: {args.mac_dir}/{clip_path.name}")
                return True

            print("Mac copy attempt failed")
            if copy_detail:
                print(f"Mac copy detail: {copy_detail}")

        if attempt < args.mac_attempts:
            time.sleep(args.mac_retry_delay)

    print("Mac copy failed after retries; clip will continue through normal VPS queue")
    return False


def upload_pair(clip_path, meta_path, args):
    if args.no_upload:
        print(f"Saved clip locally: {clip_path}")
        return False

    for attempt in range(1, args.upload_attempts + 1):
        print(f"Uploading {clip_path.name} to VPS (attempt {attempt})")

        clip_ok = upload_file(clip_path, args)
        meta_ok = upload_file(meta_path, args) if clip_ok and meta_path.exists() else False

        if clip_ok and meta_ok:
            moved = move_to_sent([clip_path, meta_path], Path(args.sent_dir))
            print("Uploaded and moved to sent_videos:")
            for path in moved:
                print(f"  {path}")
            return True

        if attempt < args.upload_attempts:
            time.sleep(args.upload_retry_delay)

    print(f"Upload failed. Clip remains queued: {clip_path}")
    return False


def event_crossed_both_lines(event):
    return event.get("line1_frame") is not None and event.get("line2_frame") is not None


def metadata_crossed_both_lines(meta_path):
    try:
        with meta_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return False

    return data.get("line1_frame") is not None and data.get("line2_frame") is not None


def discard_clip(paths, reason):
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"Could not remove incomplete clip file {path}: {exc}")

    print(f"Discarded incomplete clip: {reason}")


def retry_queue(args):
    queue_dir = Path(args.queue_dir)
    if not queue_dir.exists():
        return 0

    uploaded = 0
    for clip_path in queued_video_paths(queue_dir):
        with active_transfer_lock:
            if str(clip_path) in active_transfer_paths:
                continue

        meta_path = clip_path.with_suffix(".json")
        if not meta_path.exists():
            print(f"Skipping queued clip without metadata: {clip_path}")
            continue

        if not metadata_crossed_both_lines(meta_path):
            if args.keep_incomplete:
                print(f"Skipping incomplete queued clip: {clip_path}")
            else:
                discard_clip([clip_path, meta_path], "queued clip did not cross both lines")
            continue

        if upload_pair(clip_path, meta_path, args):
            uploaded += 1

    return uploaded


def copy_and_upload_pair(clip_path, meta_path, args):
    transfer_keys = {str(clip_path), str(meta_path)}
    with active_transfer_lock:
        active_transfer_paths.update(transfer_keys)

    try:
        copy_pair_to_mac(clip_path, meta_path, args)
        upload_pair(clip_path, meta_path, args)
    finally:
        with active_transfer_lock:
            active_transfer_paths.difference_update(transfer_keys)


def start_background_transfer(clip_path, meta_path, args):
    thread = threading.Thread(
        target=copy_and_upload_pair,
        args=(clip_path, meta_path, args),
        name=f"transfer-{clip_path.name}",
    )
    thread.start()
    transfer_threads.append(thread)
    print(f"Started background transfer for {clip_path.name}")


def wait_for_background_transfers():
    live_threads = [thread for thread in transfer_threads if thread.is_alive()]
    if live_threads:
        print(f"Waiting for {len(live_threads)} background transfer(s) to finish")

    for thread in live_threads:
        thread.join()


def finish_clip(writer, event, args, source, lines, stop_reason, end_frame):
    writer.release()
    event["stop_reason"] = stop_reason
    event["clip_end_frame"] = end_frame

    metadata = write_metadata(event["meta_path"], args, source, lines, event)
    speed = metadata.get("speed_kmh")

    raw_speed = metadata.get("raw_speed_kmh")
    if metadata.get("speed_rejected"):
        print(
            f"Clip complete: {event['clip_path']} | rejected speed "
            f"{raw_speed:.1f} km/h ({metadata.get('speed_rejection_reason')})"
        )
    elif speed is not None:
        print(f"Clip complete: {event['clip_path']} | estimated speed {speed:.1f} km/h")
    else:
        print(f"Clip complete: {event['clip_path']} | speed unavailable")

    if event_crossed_both_lines(event):
        start_background_transfer(event["clip_path"], event["meta_path"], args)
    elif args.keep_incomplete:
        print(f"Keeping incomplete clip locally: {event['clip_path']}")
    else:
        discard_clip(
            [event["clip_path"], event["meta_path"]],
            f"line B was not crossed ({stop_reason})",
        )

    return metadata


def start_stream_server(args):
    if args.no_stream:
        return None

    thread = threading.Thread(
        target=lambda: app.run(
            host=args.stream_host,
            port=args.stream_port,
            debug=False,
            use_reloader=False,
            threaded=True,
        ),
        daemon=True,
    )
    thread.start()
    print(f"Live stream serving on http://{args.stream_host}:{args.stream_port}/video_feed")
    return thread


def start_reverse_tunnel(args):
    if args.no_tunnel or args.no_stream:
        return None

    remote = f"{args.vps_user}@{args.vps_ip}"
    forward = (
        f"127.0.0.1:{args.tunnel_port}:"
        f"127.0.0.1:{args.stream_port}"
    )
    command = [
        "ssh",
        "-N",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-R",
        forward,
        remote,
    ]

    log_path = Path(args.tunnel_log)
    try:
        log_file = log_path.open("ab")
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=log_file,
        )
    except OSError as exc:
        print(f"Could not start reverse tunnel: {exc}")
        return None

    time.sleep(2)
    if process.poll() is not None:
        print("Reverse tunnel exited immediately. The VPS stream proxy may be unavailable.")
        try:
            print(log_path.read_text(errors="replace")[-1000:])
        except OSError:
            pass
        return None

    print(
        "Reverse tunnel active: "
        f"VPS http://127.0.0.1:{args.tunnel_port}/video_feed -> Pi port {args.stream_port}"
    )
    return process


def process_source(args):
    source = parse_source(args.source)
    lines = apply_line_order(load_lines(args.lines), args.line_order)

    if args.preview and not has_gui_display():
        print("No GUI display is available, so --preview has been disabled.")
        args.preview = False

    queue_dir = Path(args.queue_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    Path(args.sent_dir).mkdir(parents=True, exist_ok=True)

    if args.retry_only:
        uploaded = retry_queue(args)
        print(f"Uploaded {uploaded} queued clip(s)")
        return 0

    apply_v4l2_controls(source, args)
    cap = open_capture(source, args)
    ensure_camera_settings(cap, args)

    if not cap.isOpened():
        print(f"Could not open source: {source_label(source)}")
        return 1

    describe_capture(cap)
    ok, frame = cap.read()
    if not ok:
        print("Could not read the first frame from the source")
        cap.release()
        return 1

    height, width = frame.shape[:2]
    size = (width, height)
    direction = 1 if lines["line_b"] > lines["line_a"] else -1
    print(
        f"Using Line 1 at y={lines['line_a']} and Line 2 at y={lines['line_b']} "
        f"({args.line_order})"
    )
    process_scale = max(0.1, min(1.0, args.process_scale))
    detect_lines = scale_lines(lines, process_scale)
    detect_line_padding = max(1, int(args.line_band_padding * process_scale))
    if process_scale < 0.999:
        print(
            f"Processing detection at {process_scale:.2f} scale "
            f"({int(width * process_scale)}x{int(height * process_scale)}); recording remains {width}x{height}"
        )
        args.line_margin = max(1, int(round(args.line_margin * process_scale)))
        args.min_contour_area = max(1.0, args.min_contour_area * process_scale * process_scale)
        args.min_box_width = max(1, int(round(args.min_box_width * process_scale)))
        args.min_box_height = max(1, int(round(args.min_box_height * process_scale)))

    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=args.bg_history,
        varThreshold=args.bg_threshold,
        detectShadows=args.detect_shadows,
    )
    fps, frame, probe_frames = probe_camera_fps(cap, frame, source, subtractor, args)
    pre_roll_frames = max(1, int(args.pre_roll_seconds * fps))
    after_line2_frames = max(1, int(args.after_line2_seconds * fps))
    max_clip_frames = max(1, int(args.max_clip_seconds * fps))
    line2_timeout_frames = (
        max(1, int(args.line2_timeout_seconds * fps))
        if args.line2_timeout_seconds and args.line2_timeout_seconds > 0
        else None
    )
    detect_height = int(round(height * process_scale))
    line_top = max(0, min(detect_lines["line_a"], detect_lines["line_b"]) - detect_line_padding)
    line_bottom = min(detect_height, max(detect_lines["line_a"], detect_lines["line_b"]) + detect_line_padding)

    for _ in range(args.warmup_frames):
        live_stream.update(frame, source, args.stream_fps)
        subtractor.apply(
            make_processing_frame(frame, process_scale),
            learningRate=args.learning_rate,
        )
        ok, frame = cap.read()
        if not ok:
            print("Source ended during warmup")
            cap.release()
            return 1

    pre_roll = deque(maxlen=pre_roll_frames)
    state = "waiting"
    writer = None
    event = None
    frame_index = probe_frames + args.warmup_frames
    clips_recorded = 0
    line2_after_count = 0
    line2_lost_count = 0
    cooldown_frames = 0
    last_retry = 0.0
    latest_speed = None
    previous_wait_edge = None
    previous_record_edge = None
    line1_confirm_count = 0
    line1_candidate_frame = None
    previous_wrong_way_edge = None
    wrong_way_ignore = False
    vehicle_detector = VehicleDetector(args)

    while True:
        frame_index += 1
        live_stream.update(frame, source, args.stream_fps)
        processing_frame = make_processing_frame(frame, process_scale)
        boxes, motion_box, _mask = detect_motion(
            processing_frame, subtractor, args, line_top, line_bottom
        )
        if motion_box and not motion_box_is_vehicle_like(motion_box, processing_frame.shape, args):
            motion_box = None
        current_edge = leading_edge(motion_box, direction) if motion_box else None
        wrong_way_edge = leading_edge(motion_box, -direction) if motion_box else None

        if args.preview:
            overlay = draw_overlay(
                frame,
                lines,
                scale_boxes(boxes, 1.0 / process_scale),
                scale_box(motion_box, 1.0 / process_scale),
                state,
                latest_speed,
            )
            cv2.imshow(WINDOW_NAME, overlay)
            key = cv2.waitKey(args.preview_delay_ms) & 0xFF
            if key == ord("q"):
                break

        if state == "waiting":
            pre_roll.append(frame.copy())

            crossed_line_2_first = (
                motion_box
                and edge_crossed_line(
                    previous_wrong_way_edge,
                    wrong_way_edge,
                    lines["line_b"],
                    -direction,
                    args.line_margin,
                )
            )

            if crossed_line_2_first:
                wrong_way_ignore = True
                line1_confirm_count = 0
                line1_candidate_frame = None
                print("Line 2 crossed before Line 1; ignoring object until motion clears")

            if wrong_way_ignore:
                if not motion_box:
                    wrong_way_ignore = False
                    previous_wait_edge = None
                    previous_wrong_way_edge = None
                    print("Wrong-way object cleared; waiting for Line 1")
                elif wrong_way_edge is not None:
                    previous_wrong_way_edge = wrong_way_edge

                ok, frame = cap.read()
                if not ok:
                    break
                continue

            crossed_line_1_now = (
                motion_box
                and edge_crossed_line(
                    previous_wait_edge,
                    current_edge,
                    lines["line_a"],
                    direction,
                    args.line_margin,
                )
            )
            vehicle_confirmed = (
                vehicle_detector.confirm(processing_frame, motion_box, frame_index, args)
                if crossed_line_1_now or line1_confirm_count
                else False
            )

            if crossed_line_1_now and vehicle_confirmed:
                line1_confirm_count = 1
                line1_candidate_frame = frame_index
            elif line1_confirm_count and motion_box and edge_past_line(
                current_edge,
                lines["line_a"],
                direction,
                args.line_margin,
            ) and vehicle_confirmed:
                line1_confirm_count += 1
            elif not motion_box:
                line1_confirm_count = 0
                line1_candidate_frame = None
            elif crossed_line_1_now and not vehicle_confirmed:
                print("Line 1 motion ignored: no vehicle confirmed")

            crossed_line_1 = line1_confirm_count >= args.line1_confirm_frames

            if cooldown_frames > 0:
                cooldown_frames -= 1
                line1_confirm_count = 0
                line1_candidate_frame = None
            elif crossed_line_1:
                clip_path, meta_path = make_clip_paths(queue_dir, source, args)
                writer = open_writer(clip_path, fps, size, args.fourcc, args.writer_quality)

                for buffered_frame in pre_roll:
                    writer.write(buffered_frame)

                event = {
                    "clip_path": clip_path,
                    "meta_path": meta_path,
                    "fps": fps,
                    "direction": direction,
                    "clip_start_frame": frame_index - len(pre_roll) + 1,
                    "line1_frame": line1_candidate_frame or frame_index,
                    "line2_frame": None,
                    "vehicle_extent_pixels": motion_box[3],
                }
                line2_after_count = 0
                line2_lost_count = 0
                line1_confirm_count = 0
                line1_candidate_frame = None
                previous_record_edge = current_edge
                state = "recording"
                print(f"Line 1 crossed. Recording {clip_path}")

            if current_edge is not None:
                previous_wait_edge = current_edge
            elif not motion_box:
                previous_wait_edge = None

            if wrong_way_edge is not None:
                previous_wrong_way_edge = wrong_way_edge
            elif not motion_box:
                previous_wrong_way_edge = None

            if (
                not args.no_upload
                and time.monotonic() - last_retry >= args.retry_interval
            ):
                retry_queue(args)
                last_retry = time.monotonic()

        elif state == "recording":
            writer.write(frame)
            clip_frames = frame_index - event["clip_start_frame"] + 1

            if motion_box:
                line2_lost_count = 0
                event["vehicle_extent_pixels"] = max(
                    event["vehicle_extent_pixels"], motion_box[3]
                )

                if event["line2_frame"] is None and edge_crossed_line(
                    previous_record_edge,
                    current_edge,
                    lines["line_b"],
                    direction,
                    args.line_margin,
                ):
                    event["line2_frame"] = frame_index
                    print("Line 2 crossed")

                if event["line2_frame"] is not None and trailing_edge_crossed_line(
                    motion_box,
                    lines["line_b"],
                    direction,
                    event["vehicle_extent_pixels"],
                    args.line_margin,
                ):
                    line2_after_count += 1
                else:
                    line2_after_count = 0

                previous_record_edge = current_edge
            elif event["line2_frame"] is not None:
                line2_lost_count += 1
            else:
                previous_record_edge = None

            stop_reason = None
            if line2_after_count >= after_line2_frames:
                stop_reason = "vehicle_fully_crossed_line_2"
            elif line2_lost_count >= after_line2_frames:
                stop_reason = "motion_lost_after_line_2"
            elif (
                event["line2_frame"] is None
                and line2_timeout_frames is not None
                and frame_index - event["line1_frame"] >= line2_timeout_frames
            ):
                stop_reason = "line_2_timeout"
            elif clip_frames >= max_clip_frames:
                stop_reason = "max_clip_seconds_reached"

            if stop_reason:
                metadata = finish_clip(
                    writer, event, args, source, lines, stop_reason, frame_index
                )
                latest_speed = metadata.get("speed_kmh")
                clips_recorded += 1
                state = "waiting"
                writer = None
                event = None
                pre_roll.clear()
                previous_wait_edge = None
                previous_record_edge = None
                line1_confirm_count = 0
                line1_candidate_frame = None
                previous_wrong_way_edge = None
                wrong_way_ignore = False
                cooldown_frames = int(args.cooldown_seconds * fps)

                if args.single_clip:
                    break

        ok, frame = cap.read()
        if not ok:
            break

    if writer is not None and event is not None:
        finish_clip(writer, event, args, source, lines, "source_ended", frame_index)
        clips_recorded += 1

    cap.release()
    if args.preview:
        cv2.destroyAllWindows()

    wait_for_background_transfers()
    print(f"Finished. Recorded {clips_recorded} clip(s).")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Serve a Pi camera stream and record vehicle clips crossing two lines."
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="Camera index, video path, or stream URL. Defaults to camera 0.",
    )
    parser.add_argument("--lines", default=LINES_FILE, help="Calibration JSON path.")
    parser.add_argument("--queue-dir", default=QUEUE_DIR, help="Pending video queue directory.")
    parser.add_argument("--sent-dir", default=SENT_DIR, help="Directory for uploaded clips.")
    parser.add_argument("--single-clip", action="store_true", help="Stop after one clip.")
    parser.add_argument("--retry-only", action="store_true", help="Only upload queued clips.")
    parser.add_argument(
        "--keep-incomplete",
        action="store_true",
        help="Keep clips that cross line A but never cross line B. By default they are deleted.",
    )

    parser.add_argument("--fps", type=float, help="Override capture FPS.")
    parser.add_argument(
        "--fps-probe-seconds",
        type=float,
        default=2.0,
        help="Measure real camera FPS for this many seconds before detection to avoid fast/slow playback.",
    )
    parser.add_argument(
        "--process-scale",
        type=float,
        default=0.5,
        help="Downscale frames for Pi-side detection while keeping recorded video at full camera resolution.",
    )
    parser.add_argument("--camera-width", type=int, default=1920, help="Camera capture width.")
    parser.add_argument("--camera-height", type=int, default=1080, help="Camera capture height.")
    parser.add_argument("--camera-fps", type=float, default=30.0, help="Requested camera FPS.")
    parser.add_argument("--camera-fourcc", default="MJPG", help="Requested camera input fourcc for USB cameras.")
    parser.add_argument(
        "--camera-controls",
        default="auto_exposure=3,exposure_dynamic_framerate=1,brightness=0,contrast=32,saturation=60,hue=0,white_balance_automatic=1,gamma=100,gain=0,power_line_frequency=1,sharpness=2,backlight_compensation=1",
        help="Comma-separated v4l2 controls to apply before capture. Defaults restore the USB camera baseline auto settings.",
    )
    parser.add_argument(
        "--exposure-time",
        type=int,
        help="Set manual exposure_time_absolute for USB cameras. Lower values reduce motion blur but need more light.",
    )
    parser.add_argument(
        "--gain",
        type=int,
        help="Set USB camera gain. Useful with low manual exposure, but too much gain adds noise.",
    )
    parser.add_argument("--fourcc", default="MJPG", help="OpenCV VideoWriter fourcc. MJPG writes high-quality .avi clips.")
    parser.add_argument("--writer-quality", type=float, default=95.0, help="Requested VideoWriter quality when supported.")

    parser.add_argument("--pre-roll-seconds", type=float, default=0.5)
    parser.add_argument("--after-line2-seconds", type=float, default=0.2)
    parser.add_argument(
        "--max-valid-speed-kmh",
        type=float,
        default=100.0,
        help="Reject calculated speeds above this value from dashboard metadata while still logging raw_speed_kmh.",
    )
    parser.add_argument(
        "--line2-timeout-seconds",
        type=float,
        default=6.0,
        help="Discard a Line A recording if Line B is not crossed within this many seconds. Use 0 to disable.",
    )
    parser.add_argument("--cooldown-seconds", type=float, default=0.5)
    parser.add_argument("--max-clip-seconds", type=float, default=20.0)

    parser.add_argument("--line-band-padding", type=int, default=160)
    parser.add_argument("--line-margin", type=int, default=5)
    parser.add_argument(
        "--line-order",
        choices=["far-to-near", "near-to-far", "file"],
        default="far-to-near",
        help="How to interpret the two calibrated Y lines. far-to-near makes Line 1 the top/furthest line.",
    )
    parser.add_argument(
        "--line1-confirm-frames",
        type=int,
        default=2,
        help="Require Line A to be crossed and remain past the line for this many frames before recording.",
    )
    parser.add_argument("--min-contour-area", type=float, default=1500.0)
    parser.add_argument("--min-box-width", type=int, default=25)
    parser.add_argument("--min-box-height", type=int, default=8)
    parser.add_argument("--min-vehicle-area-ratio", type=float, default=0.002)
    parser.add_argument("--min-vehicle-width-ratio", type=float, default=0.04)
    parser.add_argument("--min-vehicle-aspect", type=float, default=0.45)
    parser.add_argument("--vehicle-roi-left", type=float, default=0.0)
    parser.add_argument("--vehicle-roi-right", type=float, default=1.0)
    parser.add_argument(
        "--vehicle-detector",
        choices=["opencv-dnn", "shape", "none"],
        default="opencv-dnn",
        help="Confirm Line A crossings with a lightweight vehicle detector.",
    )
    parser.add_argument("--vehicle-model", default=DEFAULT_VEHICLE_MODEL)
    parser.add_argument("--vehicle-config", default=DEFAULT_VEHICLE_CONFIG)
    parser.add_argument("--vehicle-dnn-confidence", type=float, default=0.35)
    parser.add_argument("--vehicle-dnn-cache-frames", type=int, default=6)
    parser.add_argument("--vehicle-crop-padding", type=float, default=0.6)
    parser.add_argument("--box-mode", choices=["union", "largest"], default="union")
    parser.add_argument("--mask-threshold", type=int, default=200)
    parser.add_argument("--bg-history", type=int, default=120)
    parser.add_argument("--bg-threshold", type=float, default=24.0)
    parser.add_argument("--learning-rate", type=float, default=-1.0)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--detect-shadows", action="store_true")

    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--preview-delay-ms", type=int, default=1)

    parser.add_argument("--no-upload", action="store_true", help="Save clips without uploading.")
    parser.add_argument("--vps-ip", default=VPS_IP)
    parser.add_argument("--vps-user", default=VPS_USER)
    parser.add_argument("--vps-dir", default=VPS_DIR)
    parser.add_argument("--upload-attempts", type=int, default=2)
    parser.add_argument("--upload-timeout", type=int, default=60)
    parser.add_argument("--upload-retry-delay", type=float, default=2.0)
    parser.add_argument("--retry-interval", type=float, default=30.0)

    parser.add_argument("--no-mac-copy", action="store_true", help="Disable copying completed clips to the Mac.")
    parser.add_argument("--mac-user", default=MAC_BACKUP_USER)
    parser.add_argument("--mac-host", default=MAC_BACKUP_HOST)
    parser.add_argument("--mac-port", type=int, default=MAC_BACKUP_PORT)
    parser.add_argument("--mac-dir", default=MAC_BACKUP_DIR)
    parser.add_argument("--mac-timeout", type=int, default=600)
    parser.add_argument("--mac-attempts", type=int, default=3)
    parser.add_argument("--mac-retry-delay", type=float, default=5.0)

    parser.add_argument("--no-stream", action="store_true", help="Disable the Flask stream.")
    parser.add_argument("--stream-host", default="0.0.0.0")
    parser.add_argument("--stream-port", type=int, default=5000)
    parser.add_argument("--stream-fps", type=float, default=12.0)
    parser.add_argument("--no-tunnel", action="store_true", help="Disable reverse SSH tunnel.")
    parser.add_argument("--tunnel-port", type=int, default=15000)
    parser.add_argument("--tunnel-log", default="reverse_tunnel.log")
    parser.add_argument("--no-gps", action="store_true", help="Disable GPS metadata capture.")
    parser.add_argument("--gps-mode", choices=["auto", "nmea", "sim7600"], default=os.environ.get("GPS_MODE", "auto"))
    parser.add_argument("--gps-device", default=os.environ.get("GPS_DEVICE", "auto"))
    parser.add_argument("--gps-baud", type=int, default=int(os.environ.get("GPS_BAUD", "9600")))
    parser.add_argument("--gps-at-port", default=os.environ.get("GPS_AT_PORT", "auto"))
    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    gps_reader = build_gps_reader(parsed_args)
    if gps_reader is not None:
        gps_reader.start()
    start_stream_server(parsed_args)
    tunnel_process = start_reverse_tunnel(parsed_args)
    try:
        sys.exit(process_source(parsed_args))
    finally:
        if tunnel_process and tunnel_process.poll() is None:
            tunnel_process.terminate()
