import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2

import motion_clip_sender as shared


ZONE_FILE = "plate_lines.json"
QUEUE_DIR = "plate_zone_queue"
SENT_DIR = "plate_zone_sent"
WINDOW_NAME = "Plate Gate Calibrator"
DEFAULT_YOLO_ONNX_MODEL = "models/yolov8n.onnx"
VEHICLE_CLASSES = {"bicycle", "bus", "car", "motorbike", "motorcycle", "train", "truck"}
YOLO_COCO_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorbike",
    "aeroplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "sofa",
    "pottedplant",
    "bed",
    "diningtable",
    "toilet",
    "tvmonitor",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

try:
    cv2.setLogLevel(0)
except AttributeError:
    pass


def parse_source(value):
    if value is None:
        return 0
    try:
        return int(value)
    except ValueError:
        return value


def source_label(source):
    return f"camera:{source}" if isinstance(source, int) else str(source)


def suppress_jpeg_warning_lines():
    if getattr(suppress_jpeg_warning_lines, "enabled", False):
        return

    suppress_jpeg_warning_lines.enabled = True
    try:
        read_fd, write_fd = os.pipe()
        original_stderr_fd = os.dup(2)
        os.dup2(write_fd, 2)
        os.close(write_fd)
    except OSError:
        return

    def forward_stderr():
        pending = b""
        with os.fdopen(read_fd, "rb", buffering=0) as reader, os.fdopen(
            original_stderr_fd, "wb", buffering=0
        ) as original_stderr:
            while True:
                chunk = reader.read(1024)
                if not chunk:
                    break
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if b"Corrupt JPEG data" not in line:
                        original_stderr.write(line + b"\n")
            if pending and b"Corrupt JPEG data" not in pending:
                original_stderr.write(pending)

    threading.Thread(target=forward_stderr, daemon=True).start()


def has_gui_display():
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def camera_device_for_source(source):
    if isinstance(source, int):
        return f"/dev/video{source}"
    if isinstance(source, str) and source.startswith("/dev/video"):
        return source
    return None


def wait_for_camera(source, timeout_seconds):
    device = camera_device_for_source(source)
    if not device:
        return

    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while time.monotonic() <= deadline:
        if Path(device).exists():
            return
        time.sleep(0.25)

    raise FileNotFoundError(f"Camera device was not found: {device}")


def set_camera_controls(source, controls):
    device = camera_device_for_source(source)
    if not device or not controls:
        return False

    control_arg = ",".join(f"{name}={value}" for name, value in controls.items())
    result = subprocess.run(
        ["v4l2-ctl", "-d", device, f"--set-ctrl={control_arg}"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        print(f"Camera control update failed: {detail}")
        return False
    return True


def read_frame(cap, retries=4, delay_seconds=0.03):
    for _attempt in range(max(1, retries)):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True, frame
        time.sleep(delay_seconds)

    return False, None


def capture_tuning_stats(source, args, warmup_frames=8):
    cap = open_capture(source, args)
    if not cap.isOpened():
        return None

    frame = None
    ok = False
    for _ in range(max(1, warmup_frames)):
        ok, frame = read_frame(cap, retries=5, delay_seconds=0.03)
    cap.release()
    time.sleep(0.12)

    if not ok or frame is None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    return {
        "mean": mean,
        "pct_over_245": float((gray > 245).mean() * 100),
        "pct_under_20": float((gray < 20).mean() * 100),
    }


def exposure_score(stats, target):
    over_penalty = max(0.0, stats["pct_over_245"] - 8.0) * 2.0
    under_penalty = max(0.0, stats["pct_under_20"] - 8.0) * 1.5
    return abs(stats["mean"] - target) + over_penalty + under_penalty


def camera_device_name(source):
    if not isinstance(source, int):
        return ""
    try:
        return Path(f"/sys/class/video4linux/video{source}/name").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def exposure_tuning_baseline(source):
    name = camera_device_name(source).lower()
    if "emeet" in name or "smartcam s600" in name:
        return {
            "brightness": 128,
            "contrast": 128,
            "saturation": 128,
            "hue": 128,
            "white_balance_automatic": 1,
            "gamma": 128,
            "power_line_frequency": 1,
            "sharpness": 128,
            "backlight_compensation": 1,
            "focus_automatic_continuous": 1,
            "zoom_absolute": 100,
        }
    return {
        "brightness": 0,
        "contrast": 32,
        "saturation": 60,
        "hue": 0,
        "white_balance_automatic": 1,
        "gamma": 100,
        "power_line_frequency": 1,
        "sharpness": 2,
        "backlight_compensation": 1,
    }


def tune_camera_exposure(source, args):
    if not isinstance(source, int):
        return None

    baseline = exposure_tuning_baseline(source)
    candidates = []

    print("Tuning camera exposure before starting...")
    for gain in args.gain_candidates:
        for exposure in args.exposure_candidates:
            controls = {
                **baseline,
                "auto_exposure": 1,
                "exposure_time_absolute": int(exposure),
                "gain": int(gain),
            }
            set_camera_controls(source, controls)
            time.sleep(args.exposure_settle_seconds)
            stats = capture_tuning_stats(source, args)
            if not stats:
                continue
            score = exposure_score(stats, args.exposure_target)
            row = {
                "exposure": int(exposure),
                "gain": int(gain),
                "score": round(score, 2),
                **{key: round(value, 2) for key, value in stats.items()},
            }
            candidates.append(row)
            print(
                "  exp={exposure} gain={gain} mean={mean} "
                "white={pct_over_245}% black={pct_under_20}% score={score}".format(**row)
            )

    if not candidates:
        print("Exposure tuning could not read frames; falling back to camera auto settings.")
        shared.apply_v4l2_controls(source, args)
        time.sleep(0.5)
        return None

    best = min(candidates, key=lambda row: row["score"])
    final_controls = {
        **baseline,
        "auto_exposure": 1,
        "exposure_time_absolute": best["exposure"],
        "gain": best["gain"],
    }
    set_camera_controls(source, final_controls)
    time.sleep(0.5)
    Path(args.exposure_report).write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "best": best,
        "candidates": candidates,
    }, indent=2) + "\n", encoding="utf-8")
    print(
        "Selected exposure: "
        f"exposure_time_absolute={best['exposure']} gain={best['gain']} "
        f"(mean={best['mean']}, white={best['pct_over_245']}%, black={best['pct_under_20']}%)"
    )
    return best


def prepare_camera(source, args):
    wait_for_camera(source, args.camera_wait_seconds)

    if args.exposure_time is not None:
        shared.apply_v4l2_controls(source, args)
        return

    if args.exposure_tune:
        tune_camera_exposure(source, args)
    else:
        shared.apply_v4l2_controls(source, args)


def normalize_zone(x1, y1, x2, y2, frame_width, frame_height):
    left = max(0, min(int(x1), int(x2), frame_width - 1))
    right = min(frame_width, max(int(x1), int(x2)))
    top = max(0, min(int(y1), int(y2), frame_height - 1))
    bottom = min(frame_height, max(int(y1), int(y2)))
    if right - left < 10 or bottom - top < 10:
        raise ValueError("Plate zone is too small. Select a larger rectangle.")
    return {
        "x1": left,
        "y1": top,
        "x2": right,
        "y2": bottom,
        "width": right - left,
        "height": bottom - top,
    }


def build_zone_payload(zone, frame, source):
    frame_height, frame_width = frame.shape[:2]
    return {
        "version": 1,
        "type": "plate_trigger_lines",
        "orientation": "horizontal",
        "source": source_label(source),
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "LINE_A": int(zone["line_1_y"]),
        "LINE_B": int(zone["line_2_y"]),
        "line_1_y": int(zone["line_1_y"]),
        "line_2_y": int(zone["line_2_y"]),
        **zone,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def save_zone(zone, frame, source, output):
    payload = build_zone_payload(zone, frame, source)
    path = Path(output)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    print(f"Saved plate trigger lines to {path}")
    print(json.dumps(payload, indent=2))


def load_zone_from_lines(path, frame_width, frame_height):
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    line_a = data.get("line_1_y", data.get("LINE_A"))
    line_b = data.get("line_2_y", data.get("LINE_B"))
    if line_a is None or line_b is None:
        raise ValueError(f"{path} must contain LINE_A/LINE_B or line_1_y/line_2_y")

    scale_y = 1.0
    calibration_height = data.get("frame_height")
    try:
        calibration_height = float(calibration_height)
    except (TypeError, ValueError):
        calibration_height = None
    if calibration_height and calibration_height > 0:
        scale_y = float(frame_height) / calibration_height

    y1 = int(round(float(line_a) * scale_y))
    y2 = int(round(float(line_b) * scale_y))
    zone = normalize_zone(0, y1, frame_width, y2, frame_width, frame_height)
    zone["raw"] = data
    zone["source_type"] = "lines"
    zone["line_1_y"] = int(y1)
    zone["line_2_y"] = int(y2)
    zone["original_line_1_y"] = int(line_a)
    zone["original_line_2_y"] = int(line_b)
    zone["line_scale_y"] = scale_y
    return zone


def load_zone(path, frame_width, frame_height, from_lines=False):
    if from_lines:
        return load_zone_from_lines(path, frame_width, frame_height)

    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("line_1_y", data.get("LINE_A")) is not None:
        return load_zone_from_lines(path, frame_width, frame_height)

    required = ("x1", "y1", "x2", "y2")
    if not all(name in data for name in required):
        raise ValueError(f"{path} must contain x1/y1/x2/y2")

    zone = normalize_zone(
        data["x1"],
        data["y1"],
        data["x2"],
        data["y2"],
        frame_width,
        frame_height,
    )
    zone["line_1_y"] = int(zone["y1"])
    zone["line_2_y"] = int(zone["y2"])
    zone["raw"] = data
    return zone


def draw_zone(frame, zone, status=""):
    display = frame.copy()
    if zone:
        line_a = zone.get("line_1_y")
        line_b = zone.get("line_2_y")

        if line_a is not None:
            line_a = int(line_a)
            cv2.line(display, (0, line_a), (display.shape[1], line_a), (0, 255, 0), 2)
            cv2.putText(
                display,
                "Line A far",
                (10, max(24, line_a - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        if line_b is not None:
            line_b = int(line_b)
            cv2.line(display, (0, line_b), (display.shape[1], line_b), (0, 0, 255), 2)
            cv2.putText(
                display,
                "Line B near",
                (10, max(24, line_b - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    if status:
        cv2.rectangle(display, (0, 0), (display.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(
            display,
            status,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return display


def calibrate(args):
    source = parse_source(args.source)
    prepare_camera(source, args)
    cap = open_capture(source, args)
    if not cap.isOpened():
        print(f"Could not open source: {source_label(source)}")
        return 1

    ok, frame = read_frame(cap)
    if not ok:
        print("Could not read camera frame")
        cap.release()
        return 1

    frame_height, frame_width = frame.shape[:2]
    if args.line_a is not None or args.line_b is not None:
        if args.line_a is None or args.line_b is None:
            print("Use both --line-a and --line-b for headless calibration")
            cap.release()
            return 1
        zone = normalize_zone(0, args.line_a, frame_width, args.line_b, frame_width, frame_height)
        zone["line_1_y"] = int(args.line_a)
        zone["line_2_y"] = int(args.line_b)
        save_zone(zone, frame, source, args.output)
        cap.release()
        return 0

    if not has_gui_display():
        print("No GUI display is available for click calibration.")
        print("Use SSH X forwarding/VNC, or pass: --line-a Y1 --line-b Y2")
        cap.release()
        return 1

    lines = []
    current_frame = frame
    paused = bool(args.pause)
    saved = False

    def on_click(event, x, y, _flags, _param):
        nonlocal saved
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(lines) >= 2:
            print("Both lines are already set. Press r to reset.")
            return
        lines.append(int(y))
        label = "Line A (farthest)" if len(lines) == 1 else "Line B (closest)"
        print(f"{label} = {y}")
        if len(lines) == 2:
            zone = normalize_zone(
                0,
                lines[0],
                current_frame.shape[1],
                lines[1],
                current_frame.shape[1],
                current_frame.shape[0],
            )
            zone["line_1_y"] = int(lines[0])
            zone["line_2_y"] = int(lines[1])
            save_zone(zone, current_frame, source, args.output)
            saved = True

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_click)

    while True:
        zone = None
        if len(lines) == 1:
            zone = {
                "x1": 0,
                "y1": lines[0],
                "x2": current_frame.shape[1],
                "y2": lines[0],
                "width": current_frame.shape[1],
                "height": 0,
                "line_1_y": lines[0],
                "line_2_y": None,
            }
        elif len(lines) == 2:
            zone = normalize_zone(
                0,
                lines[0],
                current_frame.shape[1],
                lines[1],
                current_frame.shape[1],
                current_frame.shape[0],
            )
            zone["line_1_y"] = int(lines[0])
            zone["line_2_y"] = int(lines[1])

        status = "click Line A far, then Line B near | r: reset | space: pause | q: quit"
        cv2.imshow(WINDOW_NAME, draw_zone(current_frame, zone, status))
        key = cv2.waitKey(30 if not paused else 0) & 0xFF

        if key == ord("q"):
            break
        if key == ord("r"):
            lines.clear()
            saved = False
            print("Lines reset")
            continue
        if key == ord(" "):
            paused = not paused
            continue
        if saved and args.exit_after_save:
            break

        if not paused:
            ok, next_frame = read_frame(cap, retries=1, delay_seconds=0.0)
            if ok:
                current_frame = next_frame

    cap.release()
    cv2.destroyAllWindows()
    return 0


def open_capture(source, args):
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(source)

    if args.camera_fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.camera_fourcc))
    if args.camera_width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    if args.camera_height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    if args.camera_fps:
        cap.set(cv2.CAP_PROP_FPS, args.camera_fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass
    return cap


def capture_description(cap):
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc_value = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_value >> 8 * index) & 0xFF) for index in range(4))
    return width, height, fps, fourcc


def probe_capture_fps(cap, first_frame, source, args):
    nominal_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if args.fps or not isinstance(source, int) or args.fps_probe_seconds <= 0:
        return args.fps or nominal_fps, first_frame, 0

    frames = 0
    frame = first_frame
    start = time.monotonic()
    deadline = start + args.fps_probe_seconds

    while time.monotonic() < deadline:
        frames += 1
        ok, next_frame = read_frame(cap, retries=1, delay_seconds=0.0)
        if not ok:
            break
        frame = next_frame

    elapsed = time.monotonic() - start
    measured_fps = frames / elapsed if elapsed > 0 and frames > 1 else None
    if measured_fps and measured_fps > 1:
        print(f"Measured camera FPS: {measured_fps:.1f} (driver reported {nominal_fps:.1f})")
        return measured_fps, frame, frames

    print(f"Could not measure camera FPS; using driver reported {nominal_fps:.1f}")
    return nominal_fps, frame, frames


def clamp_box(box, frame_shape):
    x, y, width, height = box
    frame_height, frame_width = frame_shape[:2]
    x1 = max(0, min(frame_width - 1, int(round(x))))
    y1 = max(0, min(frame_height - 1, int(round(y))))
    x2 = max(x1 + 1, min(frame_width, int(round(x + width))))
    y2 = max(y1 + 1, min(frame_height, int(round(y + height))))
    return x1, y1, x2 - x1, y2 - y1


def detection_roi(frame, zone, args):
    frame_height, frame_width = frame.shape[:2]
    top = max(0, min(zone["line_1_y"], zone["line_2_y"]) - args.line_band_padding)
    bottom = min(frame_height, max(zone["line_1_y"], zone["line_2_y"]) + args.line_band_padding)
    if bottom - top < 16:
        top = max(0, min(zone["line_1_y"], zone["line_2_y"]) - 80)
        bottom = min(frame_height, max(zone["line_1_y"], zone["line_2_y"]) + 80)
    return {"x1": 0, "y1": top, "x2": frame_width, "y2": bottom}


def box_area(box):
    _x, _y, width, height = box
    return max(0, width) * max(0, height)


def leading_edge(box, direction):
    _x, y, _width, height = box
    return y + height if direction > 0 else y


def edge_crossed_line(previous_edge, current_edge, line_y, direction, margin):
    if previous_edge is None or current_edge is None:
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
    _x, y, _width, height = box
    extent = max(vehicle_extent, height)
    if direction > 0:
        return y + height - extent > line_y + margin
    return y + extent < line_y - margin


def normalize_label(label):
    if label == "motorcycle":
        return "motorbike"
    if label == "couch":
        return "sofa"
    return label


def make_detection(box, label, confidence, source):
    return {
        "box": box,
        "label": normalize_label(label),
        "confidence": float(confidence),
        "source": source,
        "area": box_area(box),
    }


def yolo_indices(indices):
    if indices is None:
        return []
    if hasattr(indices, "flatten"):
        return [int(index) for index in indices.flatten()]
    flattened = []
    for item in indices:
        if isinstance(item, (list, tuple)):
            flattened.extend(int(value) for value in item)
        else:
            flattened.append(int(item))
    return flattened


class VehicleBoxDetector:
    def __init__(self, args):
        self.mode = args.vehicle_detector
        self.net = None

        if self.mode == "yolo-onnx":
            model_path = Path(args.yolo_model)
            if model_path.exists():
                try:
                    self.net = cv2.dnn.readNetFromONNX(str(model_path))
                    print(f"Vehicle detector enabled: YOLO ONNX ({model_path})")
                    return
                except cv2.error as exc:
                    print(f"Could not load YOLO ONNX model; falling back to OpenCV DNN: {exc}")
            else:
                print(f"YOLO ONNX model missing at {model_path}; falling back to OpenCV DNN")
            self.mode = "opencv-dnn"

        if self.mode == "opencv-dnn":
            model_path = Path(args.vehicle_model)
            config_path = Path(args.vehicle_config)
            if model_path.exists() and config_path.exists():
                self.net = cv2.dnn.readNetFromCaffe(str(config_path), str(model_path))
                print(f"Vehicle detector enabled: OpenCV DNN ({model_path})")
            else:
                print(
                    "OpenCV DNN model/config missing; falling back to motion boxes. "
                    f"Expected {model_path} and {config_path}"
                )
                self.mode = "motion"

    def detect(self, frame, roi, args):
        if self.mode == "yolo-onnx" and self.net is not None:
            return detect_yolo_onnx_boxes(self.net, frame, roi, args)
        if self.mode == "opencv-dnn" and self.net is not None:
            return detect_mobilenet_boxes(self.net, frame, roi, args)
        return []


def detect_yolo_onnx_boxes(net, frame, roi, args):
    crop = frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]
    if crop.size == 0:
        return []

    crop_height, crop_width = crop.shape[:2]
    image_size = int(args.yolo_imgsz)
    blob = cv2.dnn.blobFromImage(
        crop,
        scalefactor=1 / 255.0,
        size=(image_size, image_size),
        mean=(0, 0, 0),
        swapRB=True,
        crop=False,
    )
    net.setInput(blob)
    output = net.forward()
    predictions = output[0] if isinstance(output, (list, tuple)) else output
    predictions = predictions.squeeze()

    if predictions.ndim == 1:
        predictions = predictions.reshape(1, -1)
    if predictions.shape[0] < predictions.shape[1] and predictions.shape[0] >= 6:
        predictions = predictions.T

    boxes = []
    confidences = []
    labels = []
    scale_x = crop_width / float(image_size)
    scale_y = crop_height / float(image_size)

    for row in predictions:
        if len(row) == 6:
            x1, y1, x2, y2, confidence, class_id = row[:6]
            class_id = int(class_id)
        else:
            scores = row[4:]
            class_id = int(scores.argmax())
            confidence = float(scores[class_id])
            cx, cy, box_width, box_height = row[:4]
            x1 = cx - box_width / 2
            y1 = cy - box_height / 2
            x2 = cx + box_width / 2
            y2 = cy + box_height / 2

        if confidence < args.vehicle_confidence:
            continue
        if class_id < 0 or class_id >= len(YOLO_COCO_CLASSES):
            continue

        label = normalize_label(YOLO_COCO_CLASSES[class_id])
        if label not in VEHICLE_CLASSES:
            continue

        box = clamp_box(
            (
                roi["x1"] + x1 * scale_x,
                roi["y1"] + y1 * scale_y,
                (x2 - x1) * scale_x,
                (y2 - y1) * scale_y,
            ),
            frame.shape,
        )
        boxes.append(box)
        confidences.append(float(confidence))
        labels.append(label)

    if not boxes:
        return []

    keep = yolo_indices(
        cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            args.vehicle_confidence,
            args.yolo_nms_threshold,
        )
    )
    return [
        make_detection(boxes[index], labels[index], confidences[index], "yolo-onnx")
        for index in keep
    ]


def detect_mobilenet_boxes(net, frame, roi, args):
    crop = frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]
    if crop.size == 0:
        return []

    crop_height, crop_width = crop.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(crop, (300, 300)),
        0.007843,
        (300, 300),
        127.5,
    )
    net.setInput(blob)
    detections = net.forward()
    candidates = []

    for index in range(detections.shape[2]):
        confidence = float(detections[0, 0, index, 2])
        if confidence < args.vehicle_confidence:
            continue

        class_id = int(detections[0, 0, index, 1])
        if class_id < 0 or class_id >= len(shared.MOBILENET_SSD_CLASSES):
            continue

        label = shared.MOBILENET_SSD_CLASSES[class_id]
        if label not in VEHICLE_CLASSES:
            continue

        box_values = detections[0, 0, index, 3:7]
        x1 = float(box_values[0]) * crop_width
        y1 = float(box_values[1]) * crop_height
        x2 = float(box_values[2]) * crop_width
        y2 = float(box_values[3]) * crop_height
        box = clamp_box(
            (roi["x1"] + x1, roi["y1"] + y1, x2 - x1, y2 - y1),
            frame.shape,
        )
        candidates.append(make_detection(box, label, confidence, "opencv-dnn"))

    return candidates


def motion_boxes_in_roi(subtractor, frame, roi, args):
    crop = frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]
    if crop.size == 0:
        return [], 0.0

    scale = max(0.05, min(1.0, args.process_scale))
    processing = crop
    if scale < 0.999:
        processing = cv2.resize(
            crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    mask = subtractor.apply(processing, learningRate=args.learning_rate)
    _, mask = cv2.threshold(mask, args.mask_threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    best_area = 0.0
    for contour in contours:
        area = float(cv2.contourArea(contour))
        best_area = max(best_area, area)
        if area < args.motion_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if width < args.min_box_width or height < args.min_box_height:
            continue
        box = clamp_box(
            (
                roi["x1"] + x / scale,
                roi["y1"] + y / scale,
                width / scale,
                height / scale,
            ),
            frame.shape,
        )
        candidates.append(make_detection(box, "motion", min(1.0, area / max(1.0, args.motion_area)), "motion"))

    return candidates, best_area


def choose_primary_detection(candidates):
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item["confidence"], item["area"]))


def clip_extension(fourcc):
    return ".avi" if fourcc.upper() in {"MJPG", "XVID"} else ".mp4"


def make_paths(args, source):
    queue_dir = Path(args.queue_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    source_name = f"platecam{source}" if isinstance(source, int) else Path(str(source)).stem
    safe_source = "".join(char if char.isalnum() or char in "-_" else "_" for char in source_name)
    clip = queue_dir / f"{safe_source}_{timestamp}{clip_extension(args.fourcc)}"
    return clip, clip.with_suffix(".json")


def open_writer(path, fps, size, args):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*args.fourcc),
        fps,
        size,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer: {path}")
    if args.writer_quality is not None:
        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, float(args.writer_quality))
    return writer


def write_metadata(path, args, source, zone, event, gps_reader):
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "event_type": "plate_line_trigger",
        "source": source_label(source),
        "clip_file": event["clip_path"].name,
        "zone_file": str(args.zone),
        "zone": {key: zone[key] for key in ("x1", "y1", "x2", "y2", "width", "height")},
        "line_1_y": zone["line_1_y"],
        "line_2_y": zone["line_2_y"],
        "trigger_mode": args.trigger_mode,
        "vehicle_detector": args.vehicle_detector,
        "trigger_frame": event.get("line1_frame", event.get("trigger_frame")),
        "trigger_time_seconds": event.get("line1_frame", event.get("trigger_frame", 0)) / max(1.0, event["fps"]),
        "clip_start_frame": event["clip_start_frame"],
        "clip_end_frame": event["clip_end_frame"],
        "line1_frame": event.get("line1_frame"),
        "line2_frame": event.get("line2_frame"),
        "line1_time_seconds": event.get("line1_frame", 0) / max(1.0, event["fps"]),
        "line2_time_seconds": (
            event["line2_frame"] / max(1.0, event["fps"])
            if event.get("line2_frame") is not None
            else None
        ),
        "fps": event["fps"],
        "vehicle_label": event.get("vehicle_label"),
        "vehicle_confidence": event.get("vehicle_confidence"),
        "motion_score": event.get("motion_score"),
        "stop_reason": event["stop_reason"],
        "camera_role": args.camera_role,
    }
    if gps_reader is not None:
        payload.update(gps_reader.snapshot())

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    return payload


def transfer_worker(work_queue, args):
    while True:
        item = work_queue.get()
        if item is None:
            work_queue.task_done()
            return
        clip_path, meta_path = item
        try:
            mac_ok = shared.copy_pair_to_mac(clip_path, meta_path, args)
            if mac_ok:
                print(f"Mac transfer complete: {args.mac_dir.rstrip('/')}/{clip_path.name}")
            if args.no_upload:
                print(f"VPS upload disabled for this test: {clip_path}")
            else:
                shared.upload_pair(clip_path, meta_path, args)
        finally:
            work_queue.task_done()


def finish_clip(writer, event, args, source, zone, stop_reason, end_frame, gps_reader, transfers):
    writer.release()
    event["clip_end_frame"] = end_frame
    event["stop_reason"] = stop_reason
    write_metadata(event["meta_path"], args, source, zone, event, gps_reader)

    if event.get("line2_frame") is not None:
        print(f"Plate gate clip complete: {event['clip_path']} ({stop_reason})")
        transfers.put((event["clip_path"], event["meta_path"]))
        return True

    if args.keep_incomplete:
        print(f"Keeping incomplete clip locally: {event['clip_path']} ({stop_reason})")
        return True

    shared.discard_clip(
        [event["clip_path"], event["meta_path"]],
        f"Line 2 was not crossed ({stop_reason})",
    )
    return False


def run_sender(args):
    source = parse_source(args.source)
    prepare_camera(source, args)
    cap = open_capture(source, args)
    if not cap.isOpened():
        print(f"Could not open source: {source_label(source)}")
        return 1

    width, height, fps, fourcc = capture_description(cap)
    print(f"Capture mode: {width:.0f}x{height:.0f} @ {fps:.1f} fps fourcc={fourcc!r}")
    size = (int(width), int(height))

    ok, first_frame = read_frame(cap)
    if not ok:
        print("Could not read first frame")
        cap.release()
        return 1
    fps, first_frame, probe_frames = probe_capture_fps(cap, first_frame, source, args)

    zone = load_zone(args.zone, first_frame.shape[1], first_frame.shape[0], args.zone_from_lines)
    line_a = int(zone["line_1_y"])
    line_b = int(zone["line_2_y"])
    direction = 1 if line_b > line_a else -1
    direction_name = "down the frame" if direction > 0 else "up the frame"
    print(f"Using plate trigger gates: Line A y={line_a}, Line B y={line_b} ({direction_name})")
    if zone.get("source_type") == "lines":
        print(
            "Built trigger zone from speed lines: "
            f"Line 1={zone.get('original_line_1_y', zone['line_1_y'])}, "
            f"Line 2={zone.get('original_line_2_y', zone['line_2_y'])}, "
            f"scale_y={zone['line_scale_y']:.3f}"
        )

    detector = VehicleBoxDetector(args)
    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=args.bg_history,
        varThreshold=args.bg_threshold,
        detectShadows=False,
    )
    gps_reader = shared.build_gps_reader(args)
    if gps_reader is not None:
        gps_reader.start()

    transfers = queue.Queue()
    transfer_thread = threading.Thread(target=transfer_worker, args=(transfers, args), daemon=True)
    transfer_thread.start()

    pre_roll = deque(maxlen=max(1, int(args.pre_roll_seconds * fps)))
    after_line2_frames = max(1, int(args.after_line2_seconds * fps))
    max_clip_frames = max(1, int(args.max_clip_seconds * fps))
    line2_timeout_frames = (
        max(1, int(args.line2_timeout_seconds * fps))
        if args.line2_timeout_seconds and args.line2_timeout_seconds > 0
        else None
    )
    writer = None
    event = None
    state = "waiting"
    cooldown_frames = 0
    frame_index = probe_frames
    clips_recorded = 0
    latest_motion_score = 0.0
    latest_candidates = []
    latest_motion_candidates = []
    previous_wait_edge = None
    previous_record_edge = None
    previous_wrong_way_edge = None
    last_vehicle_detected_print_frame = -10**9
    last_motion_no_vehicle_print_frame = -10**9
    wrong_way_ignore = False
    missing_motion_checks = args.missing_clear_frames
    missing_detection_checks = args.missing_clear_frames
    line1_confirm_count = 0
    line1_candidate_frame = None
    line2_after_count = 0
    line2_lost_count = 0

    frame = first_frame
    for _ in range(max(0, args.warmup_frames)):
        roi = detection_roi(frame, zone, args)
        motion_boxes_in_roi(subtractor, frame, roi, args)
        ok, frame = read_frame(cap, retries=1, delay_seconds=0.0)
        if not ok:
            print("Source ended during warmup")
            cap.release()
            return 1

    while True:
        frame_index += 1
        should_check = frame_index % max(1, args.detect_every_frames) == 0
        primary = None
        motion_primary = None
        current_box = None
        current_edge = None
        current_motion_box = None
        current_motion_edge = None
        wrong_way_edge = None
        wrong_way_motion_edge = None
        if should_check:
            roi = detection_roi(frame, zone, args)
            latest_motion_candidates, latest_motion_score = motion_boxes_in_roi(subtractor, frame, roi, args)
            motion_primary = choose_primary_detection(latest_motion_candidates)
            if motion_primary is not None:
                missing_motion_checks = 0
                current_motion_box = motion_primary["box"]
                current_motion_edge = leading_edge(current_motion_box, direction)
                wrong_way_motion_edge = leading_edge(current_motion_box, -direction)
            else:
                missing_motion_checks += 1

            if args.trigger_mode == "motion" or detector.mode == "motion":
                latest_candidates = latest_motion_candidates
            else:
                latest_candidates = detector.detect(frame, roi, args)
                if (
                    not latest_candidates
                    and (latest_motion_score >= args.motion_area or latest_motion_candidates)
                    and frame_index - last_motion_no_vehicle_print_frame >= args.motion_no_vehicle_print_frames
                ):
                    print(
                        "Motion detected near gates, but no vehicle confirmed "
                        f"(motion_score={latest_motion_score:.0f}, detector={detector.mode})"
                    )
                    last_motion_no_vehicle_print_frame = frame_index
                if args.require_motion and latest_motion_score < args.motion_area:
                    latest_candidates = []

            primary = choose_primary_detection(latest_candidates)
            if primary is not None:
                if frame_index - last_vehicle_detected_print_frame >= args.detection_print_frames:
                    print(
                        "Vehicle confirmed near Line 1: "
                        f"{primary.get('label', primary['source'])} "
                        f"({float(primary.get('confidence') or 0.0):.2f})"
                    )
                    last_vehicle_detected_print_frame = frame_index
                missing_detection_checks = 0
                current_box = primary["box"]
                current_edge = leading_edge(current_box, direction)
                wrong_way_edge = leading_edge(current_box, -direction)
            else:
                missing_detection_checks += 1
        else:
            missing_detection_checks += 1

        if state == "waiting":
            pre_roll.append(frame.copy())

            crossed_line_b_first = (
                motion_primary is not None
                and edge_crossed_line(
                    previous_wrong_way_edge,
                    wrong_way_motion_edge,
                    line_b,
                    -direction,
                    args.line_margin,
                )
            )
            if crossed_line_b_first:
                wrong_way_ignore = True
                line1_confirm_count = 0
                line1_candidate_frame = None
                print("Line 2 crossed before Line 1; ignoring object until motion clears")

            if wrong_way_ignore:
                if missing_motion_checks >= args.missing_clear_frames:
                    wrong_way_ignore = False
                    previous_wait_edge = None
                    previous_wrong_way_edge = None
                    print("Wrong-way object cleared; waiting for Line 1")
                elif wrong_way_motion_edge is not None:
                    previous_wrong_way_edge = wrong_way_motion_edge
            else:
                crossed_line_a_now = (
                    motion_primary is not None
                    and edge_crossed_line(
                        previous_wait_edge,
                        current_motion_edge,
                        line_a,
                        direction,
                        args.line_margin,
                    )
                )
                vehicle_confirmed = primary is not None

                if crossed_line_a_now and vehicle_confirmed:
                    print(
                        "Vehicle confirmed near Line 1: "
                        f"{primary.get('label', primary['source'])} "
                        f"({float(primary.get('confidence') or 0.0):.2f})"
                    )
                    line1_confirm_count = 1
                    line1_candidate_frame = frame_index
                elif (
                    line1_confirm_count
                    and motion_primary is not None
                    and edge_past_line(current_motion_edge, line_a, direction, args.line_margin)
                    and vehicle_confirmed
                ):
                    line1_confirm_count += 1
                elif missing_motion_checks >= args.missing_clear_frames:
                    line1_confirm_count = 0
                    line1_candidate_frame = None
                elif crossed_line_a_now and not vehicle_confirmed:
                    print("Line 1 motion ignored: no vehicle confirmed")

                if cooldown_frames > 0:
                    cooldown_frames -= 1
                    line1_confirm_count = 0
                    line1_candidate_frame = None
                elif line1_confirm_count >= args.confirm_frames and motion_primary is not None:
                    vehicle_box = current_motion_box
                    vehicle_label = primary.get("label") if primary else motion_primary.get("label")
                    vehicle_confidence = primary.get("confidence") if primary else motion_primary.get("confidence")
                    clip_path, meta_path = make_paths(args, source)
                    writer = open_writer(clip_path, fps, size, args)
                    for buffered in pre_roll:
                        writer.write(buffered)
                    event = {
                        "clip_path": clip_path,
                        "meta_path": meta_path,
                        "line1_frame": line1_candidate_frame or frame_index,
                        "line2_frame": None,
                        "clip_start_frame": max(1, frame_index - len(pre_roll) + 1),
                        "fps": fps,
                        "vehicle_label": vehicle_label,
                        "vehicle_confidence": vehicle_confidence,
                        "vehicle_extent_pixels": vehicle_box[3],
                        "motion_score": latest_motion_score,
                    }
                    print(f"Line 1 crossed. Recording {clip_path}")
                    print(
                        "Line 1 crossed; waiting for Line 2 "
                        f"(timeout {args.line2_timeout_seconds:.0f}s)"
                    )
                    state = "recording"
                    previous_record_edge = current_motion_edge
                    line1_confirm_count = 0
                    line1_candidate_frame = None
                    line2_after_count = 0
                    line2_lost_count = 0

                if current_motion_edge is not None:
                    previous_wait_edge = current_motion_edge
                elif missing_motion_checks >= args.missing_clear_frames:
                    previous_wait_edge = None

                if wrong_way_motion_edge is not None:
                    previous_wrong_way_edge = wrong_way_motion_edge
                elif missing_motion_checks >= args.missing_clear_frames:
                    previous_wrong_way_edge = None

        elif state == "recording" and writer is not None and event is not None:
            writer.write(frame)
            clip_frames = frame_index - event["clip_start_frame"] + 1

            if motion_primary is not None:
                line2_lost_count = 0
                event["motion_score"] = latest_motion_score
                if primary is not None:
                    event["vehicle_label"] = primary.get("label") or event.get("vehicle_label")
                    event["vehicle_confidence"] = max(
                        float(event.get("vehicle_confidence") or 0.0),
                        float(primary.get("confidence") or 0.0),
                    )
                event["vehicle_extent_pixels"] = max(
                    int(event.get("vehicle_extent_pixels") or 0),
                    int(current_motion_box[3]),
                )

                if event["line2_frame"] is None and edge_crossed_line(
                    previous_record_edge,
                    current_motion_edge,
                    line_b,
                    direction,
                    args.line_margin,
                ):
                    event["line2_frame"] = frame_index
                    line2_after_count = 1
                    print("Line 2 crossed")
                elif event["line2_frame"] is not None:
                    if args.stop_when_line_b_crossed:
                        line2_after_count += 1
                    elif trailing_edge_crossed_line(
                        current_motion_box,
                        line_b,
                        direction,
                        event["vehicle_extent_pixels"],
                        args.line_margin,
                    ):
                        line2_after_count += 1
                    else:
                        line2_after_count = 0

                previous_record_edge = current_motion_edge
            elif event["line2_frame"] is not None:
                line2_lost_count += 1
            elif missing_motion_checks >= args.missing_clear_frames:
                previous_record_edge = None

            stop_reason = None
            if event["line2_frame"] is not None and line2_after_count >= after_line2_frames:
                stop_reason = "line_b_crossed"
            elif event["line2_frame"] is not None and line2_lost_count >= after_line2_frames:
                stop_reason = "detection_lost_after_line_b"
            elif (
                event["line2_frame"] is None
                and line2_timeout_frames is not None
                and frame_index - event["line1_frame"] >= line2_timeout_frames
            ):
                print(
                    "Line 2 was not crossed after "
                    f"{args.line2_timeout_seconds:.0f}s; ending this incomplete clip"
                )
                stop_reason = "line_b_timeout"
            elif clip_frames >= max_clip_frames:
                stop_reason = "max_clip_seconds"

            if stop_reason:
                completed = finish_clip(
                    writer,
                    event,
                    args,
                    source,
                    zone,
                    stop_reason,
                    frame_index,
                    gps_reader,
                    transfers,
                )
                if completed and event.get("line2_frame") is not None:
                    clips_recorded += 1
                writer = None
                event = None
                state = "waiting"
                pre_roll.clear()
                previous_wait_edge = None
                previous_record_edge = None
                previous_wrong_way_edge = None
                wrong_way_ignore = False
                missing_motion_checks = args.missing_clear_frames
                missing_detection_checks = args.missing_clear_frames
                cooldown_frames = int(args.cooldown_seconds * fps)
                if args.single_clip and completed:
                    break

        if args.preview:
            label = primary.get("label") if primary else "none"
            status = f"{state} | detector={detector.mode} | label={label} | motion={latest_motion_score:.0f}"
            display = draw_zone(frame, zone, status)
            for candidate in latest_candidates:
                x, y, box_width, box_height = candidate["box"]
                color = (255, 255, 255) if primary is candidate else (255, 180, 0)
                cv2.rectangle(display, (x, y), (x + box_width, y + box_height), color, 2)
                cv2.putText(
                    display,
                    f"{candidate['label']} {candidate['confidence']:.2f}",
                    (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow("Plate Zone Sender", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        ok, frame = read_frame(cap, retries=1, delay_seconds=0.0)
        if not ok:
            break

    if writer is not None and event is not None:
        completed = finish_clip(
            writer,
            event,
            args,
            source,
            zone,
            "source_ended",
            frame_index,
            gps_reader,
            transfers,
        )
        if completed and event.get("line2_frame") is not None:
            clips_recorded += 1

    cap.release()
    if args.preview:
        cv2.destroyAllWindows()

    transfers.put(None)
    transfers.join()
    print(f"Finished. Recorded {clips_recorded} plate-zone clip(s).")
    return 0


def add_common_camera_args(parser):
    parser.add_argument("source", nargs="?", help="Camera index, video path, or stream URL. Defaults to camera 0.")
    parser.add_argument("--camera-width", type=int, default=1920)
    parser.add_argument("--camera-height", type=int, default=1080)
    parser.add_argument("--camera-fps", type=float, default=30.0)
    parser.add_argument("--camera-fourcc", default="MJPG")
    parser.add_argument(
        "--show-jpeg-warnings",
        dest="suppress_jpeg_warnings",
        action="store_false",
        help="Show low-level MJPEG decoder warnings instead of filtering the harmless corrupt-JPEG messages.",
    )
    parser.set_defaults(suppress_jpeg_warnings=True)
    parser.add_argument(
        "--camera-controls",
        default="auto_exposure=3,exposure_dynamic_framerate=1,brightness=0,contrast=32,saturation=60,hue=0,white_balance_automatic=1,gamma=100,gain=0,power_line_frequency=1,sharpness=2,backlight_compensation=1",
        help="Comma-separated v4l2 controls to apply before capture. Defaults restore the USB camera baseline auto settings.",
    )
    parser.add_argument("--exposure-time", type=int)
    parser.add_argument("--gain", type=int)
    parser.add_argument("--camera-wait-seconds", type=float, default=20.0)
    parser.add_argument(
        "--no-exposure-tune",
        dest="exposure_tune",
        action="store_false",
        help="Skip the startup exposure sweep and use --camera-controls/auto exposure instead.",
    )
    parser.add_argument("--exposure-target", type=float, default=130.0)
    parser.add_argument("--exposure-settle-seconds", type=float, default=0.35)
    parser.add_argument(
        "--exposure-candidates",
        type=int,
        nargs="*",
        default=[5, 10, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320, 500],
    )
    parser.add_argument("--gain-candidates", type=int, nargs="*", default=[0])
    parser.add_argument("--exposure-report", default="last_exposure_profile.json")
    parser.add_argument("--pause", action="store_true")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calibrate two plate-camera trigger lines and copy clips when a vehicle crosses Line A then Line B."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    calibrate_parser = subparsers.add_parser("calibrate", help="Click/select two horizontal plate trigger gates.")
    add_common_camera_args(calibrate_parser)
    calibrate_parser.add_argument("--output", default=ZONE_FILE)
    calibrate_parser.add_argument("--line-a", type=int, help="Headless Line A Y coordinate, farthest from camera.")
    calibrate_parser.add_argument("--line-b", type=int, help="Headless Line B Y coordinate, closest to camera.")
    calibrate_parser.add_argument("--exit-after-save", action="store_true", default=True)

    run_parser = subparsers.add_parser("run", help="Record clips when a vehicle crosses Line A then Line B.")
    add_common_camera_args(run_parser)
    run_parser.add_argument("--zone", default=ZONE_FILE)
    run_parser.add_argument(
        "--zone-from-lines",
        action="store_true",
        help="Treat --zone as a speed lines.json file and use the band between Line A and Line B.",
    )
    run_parser.add_argument("--camera-role", default="plate")
    run_parser.add_argument("--fps", type=float)
    run_parser.add_argument(
        "--fps-probe-seconds",
        type=float,
        default=2.0,
        help="Measure real camera FPS before detection starts.",
    )
    run_parser.add_argument("--fourcc", default="MJPG")
    run_parser.add_argument("--writer-quality", type=float, default=95.0)
    run_parser.add_argument("--queue-dir", default=QUEUE_DIR)
    run_parser.add_argument("--sent-dir", default=SENT_DIR)
    run_parser.add_argument("--single-clip", action="store_true")
    run_parser.add_argument(
        "--keep-incomplete",
        action="store_true",
        help="Keep clips where Line A was crossed but Line B was not. Default is to delete them.",
    )
    run_parser.add_argument("--preview", action="store_true")
    run_parser.add_argument("--trigger-mode", choices=["vehicle", "motion"], default="vehicle")
    run_parser.add_argument(
        "--vehicle-detector",
        choices=["yolo-onnx", "opencv-dnn", "motion"],
        default="opencv-dnn",
        help="Vehicle detector used for crossing events. OpenCV DNN matches the speed script; YOLO ONNX is available as an option.",
    )
    run_parser.add_argument("--yolo-model", default=DEFAULT_YOLO_ONNX_MODEL)
    run_parser.add_argument("--yolo-imgsz", type=int, default=640)
    run_parser.add_argument("--yolo-nms-threshold", type=float, default=0.45)
    run_parser.add_argument("--vehicle-model", default=shared.DEFAULT_VEHICLE_MODEL)
    run_parser.add_argument("--vehicle-config", default=shared.DEFAULT_VEHICLE_CONFIG)
    run_parser.add_argument("--vehicle-confidence", type=float, default=0.35)
    run_parser.add_argument(
        "--require-motion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Require motion near the calibrated lines before accepting a vehicle detector trigger.",
    )
    run_parser.add_argument("--motion-area", type=float, default=1200.0)
    run_parser.add_argument("--confirm-frames", type=int, default=2)
    run_parser.add_argument("--detect-every-frames", type=int, default=2)
    run_parser.add_argument("--process-scale", type=float, default=0.6)
    run_parser.add_argument("--learning-rate", type=float, default=-1)
    run_parser.add_argument("--mask-threshold", type=int, default=220)
    run_parser.add_argument("--bg-history", type=int, default=200)
    run_parser.add_argument("--bg-threshold", type=float, default=24.0)
    run_parser.add_argument("--line-band-padding", type=int, default=220)
    run_parser.add_argument("--line-margin", type=int, default=5)
    run_parser.add_argument("--min-box-width", type=int, default=25)
    run_parser.add_argument("--min-box-height", type=int, default=10)
    run_parser.add_argument("--warmup-frames", type=int, default=8)
    run_parser.add_argument("--missing-clear-frames", type=int, default=4)
    run_parser.add_argument(
        "--detection-print-frames",
        type=int,
        default=20,
        help="Throttle terminal messages for confirmed vehicle class detections near the gates.",
    )
    run_parser.add_argument(
        "--motion-no-vehicle-print-frames",
        type=int,
        default=20,
        help="Throttle terminal messages for motion that is not confirmed as a vehicle.",
    )
    run_parser.add_argument("--pre-roll-seconds", type=float, default=0.4)
    run_parser.add_argument("--post-roll-seconds", type=float, default=1.2, help=argparse.SUPPRESS)
    run_parser.add_argument("--after-line2-seconds", type=float, default=0.2)
    run_parser.add_argument("--line2-timeout-seconds", type=float, default=20.0)
    run_parser.add_argument(
        "--stop-when-line-b-crossed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop shortly after Line B is crossed. Disable to wait until the vehicle fully clears Line B.",
    )
    run_parser.add_argument("--max-clip-seconds", type=float, default=8.0)
    run_parser.add_argument("--cooldown-seconds", type=float, default=1.0)

    run_parser.add_argument("--vps-ip", default=shared.VPS_IP)
    run_parser.add_argument("--vps-user", default=shared.VPS_USER)
    run_parser.add_argument("--vps-dir", default=shared.VPS_DIR)
    run_parser.add_argument("--no-upload", action="store_true")
    run_parser.add_argument(
        "--upload-to-vps",
        dest="no_upload",
        action="store_false",
        help="Opt in to VPS upload. By default this plate test copies to the Mac only.",
    )
    run_parser.add_argument("--upload-attempts", type=int, default=3)
    run_parser.add_argument("--upload-retry-delay", type=float, default=5.0)
    run_parser.add_argument("--upload-timeout", type=int, default=600)

    run_parser.add_argument("--mac-user", default=shared.MAC_BACKUP_USER)
    run_parser.add_argument("--mac-host", default=shared.MAC_BACKUP_HOST)
    run_parser.add_argument("--mac-port", type=int, default=shared.MAC_BACKUP_PORT)
    run_parser.add_argument("--mac-dir", default=shared.MAC_BACKUP_DIR)
    run_parser.add_argument("--no-mac-copy", action="store_true")
    run_parser.add_argument("--mac-attempts", type=int, default=3)
    run_parser.add_argument("--mac-retry-delay", type=float, default=5.0)
    run_parser.add_argument("--mac-timeout", type=int, default=600)

    run_parser.add_argument("--no-gps", action="store_true")
    run_parser.add_argument("--gps-mode", choices=["auto", "nmea", "sim7600"], default="auto")
    run_parser.add_argument("--gps-device", default="auto")
    run_parser.add_argument("--gps-baud", type=int, default=9600)
    run_parser.add_argument("--gps-at-port", default="auto")
    run_parser.set_defaults(no_upload=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if getattr(args, "suppress_jpeg_warnings", False):
        suppress_jpeg_warning_lines()
    if args.command == "calibrate":
        return calibrate(args)
    if args.command == "run":
        return run_sender(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
