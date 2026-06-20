#!/usr/bin/env python3
import argparse
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

import motion_clip_sender as speed
import plate_still_sender as stills


QUEUE_DIR = "speed_plate_test_queue"
EMEET_EXPOSURE_CONTROLS = ""
# EMEET_EXPOSURE_CONTROLS = (
#     "auto_exposure=1,"
#     "exposure_time_absolute=5,"
#     "white_balance_automatic=1,"
#     "gain=0,"
#     "power_line_frequency=1,"
#     "backlight_compensation=1,"
#     "brightness=0,"
#     "contrast=128,"
#     "gamma=128,"
#     "saturation=128,"
#     "focus_automatic_continuous=1,"
#     "zoom_absolute=100"
# )


def parse_vehicle_classes(value):
    return {
        item.strip().lower()
        for item in str(value).split(",")
        if item.strip()
    }


def resolve_lines_path(lines_arg):
    if str(lines_arg) != "auto":
        return Path(lines_arg)

    candidates = []
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        for name in (speed.LINES_FILE, "plate_lines.json"):
            path = base / name
            if path.exists():
                candidates.append(path)
        candidates.extend(path for path in base.glob("*lines*.json") if path.exists())

    unique = {}
    for path in candidates:
        try:
            unique[path.resolve()] = path
        except OSError:
            unique[path] = path

    if not unique:
        return Path(speed.LINES_FILE)

    return max(unique.values(), key=lambda path: path.stat().st_mtime)


def load_line_context(args, cap):
    lines_path = resolve_lines_path(args.lines)
    raw_lines = speed.load_lines(str(lines_path))
    ordered_lines = speed.apply_line_order(raw_lines, args.line_order)
    high_lines = speed.scale_lines_to_frame(ordered_lines, cap.high_width, cap.high_height)
    detect_scale = cap.detect_height / float(cap.high_height)
    detect_lines = speed.scale_lines(high_lines, detect_scale)
    direction = 1 if detect_lines["line_b"] > detect_lines["line_a"] else -1
    line_top = max(0, min(detect_lines["line_a"], detect_lines["line_b"]) - args.line_band_padding)
    line_bottom = min(
        cap.detect_height,
        max(detect_lines["line_a"], detect_lines["line_b"]) + args.line_band_padding,
    )
    try:
        mtime = lines_path.stat().st_mtime
    except OSError:
        mtime = None

    return {
        "path": lines_path,
        "mtime": mtime,
        "raw_lines": raw_lines,
        "high_lines": high_lines,
        "detect_lines": detect_lines,
        "direction": direction,
        "line_top": line_top,
        "line_bottom": line_bottom,
    }


def print_line_context(context, cap):
    raw = context["raw_lines"]
    raw_file = raw.get("raw", {})
    high = context["high_lines"]
    detect = context["detect_lines"]
    raw_width = raw_file.get("frame_width") or "unknown"
    raw_height = raw_file.get("frame_height") or "unknown"
    direction = "down" if context["direction"] > 0 else "up"
    print(f"Calibration loaded: {context['path']}")
    print(
        f"  raw saved: Line A={raw.get('line_a')} Line B={raw.get('line_b')} "
        f"frame={raw_width}x{raw_height} distance={raw.get('distance_metres')}m"
    )
    print(
        f"  high-res scaled: Line A={high['line_a']} Line B={high['line_b']} "
        f"at {cap.high_width}x{cap.high_height}"
    )
    print(
        f"  detection scaled: Line A={detect['line_a']} Line B={detect['line_b']} "
        f"at {cap.detect_width}x{cap.detect_height} direction={direction}"
    )


def maybe_reload_line_context(args, cap, current_context):
    if str(args.lines) == "auto":
        next_path = resolve_lines_path(args.lines)
    else:
        next_path = current_context["path"]

    try:
        next_mtime = next_path.stat().st_mtime
    except OSError:
        return current_context

    same_path = next_path.resolve() == current_context["path"].resolve()
    if same_path and next_mtime == current_context["mtime"]:
        return current_context

    context = load_line_context(args, cap)
    print("Calibration changed; reloaded latest line positions.")
    print_line_context(context, cap)
    return context


class CarDetector:
    def __init__(self, args):
        self.mode = args.vehicle_detector
        self.allowed_classes = parse_vehicle_classes(args.vehicle_classes)
        self.net = None
        self.last_frame = -10**9
        self.last_result = False
        self.last_label = ""

        if self.mode != "opencv-dnn":
            print(f"Vehicle detector mode: {self.mode}")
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
            allowed = ",".join(sorted(self.allowed_classes))
            print(f"Vehicle detector enabled: OpenCV DNN ({model_path}), allowed={allowed}")
        except cv2.error as exc:
            print(f"Could not load vehicle detector; falling back to motion shape checks: {exc}")
            self.mode = "shape"

    def confirm(self, frame, motion_box, frame_index, args):
        if motion_box is None:
            return False

        if self.mode == "none":
            return True

        if not speed.motion_box_is_vehicle_like(motion_box, frame.shape, args):
            return False

        if self.mode != "opencv-dnn" or self.net is None:
            return True

        if frame_index - self.last_frame <= args.vehicle_dnn_cache_frames:
            return self.last_result

        self.last_frame = frame_index
        self.last_result = False
        self.last_label = ""

        x1, y1, x2, y2 = speed.expand_box(motion_box, frame.shape, args.vehicle_crop_padding)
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
            if class_id < 0 or class_id >= len(speed.MOBILENET_SSD_CLASSES):
                continue

            label = speed.MOBILENET_SSD_CLASSES[class_id]
            if label not in self.allowed_classes:
                continue

            if confidence > best_conf:
                best_conf = confidence
                best_label = label

        if best_label:
            self.last_result = True
            self.last_label = best_label
            print(f"Car confirmed near Line 1: {best_label} ({best_conf:.2f})")

        return self.last_result


def make_event_paths(args, source):
    queue_dir = Path(args.queue_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    label = f"emeet{source}" if isinstance(source, int) else Path(str(source)).stem
    label = "".join(char if char.isalnum() or char in "-_" else "_" for char in label)
    stem = f"{label}_{timestamp}"
    event_dir = queue_dir / stem
    event_dir.mkdir(parents=True, exist_ok=True)
    burst_paths = [
        event_dir / (
            "still_01_line_a.jpg"
            if index == 1
            else f"still_{index:02d}_timed.jpg"
        )
        for index in range(1, len(args.burst_offsets) + 1)
    ]
    final_path = event_dir / f"still_{len(args.burst_offsets) + 1:02d}_line_b.jpg"
    meta_path = event_dir / "metadata.json"
    return stem, event_dir, burst_paths, final_path, meta_path


def capture_latest_highres(cap, destination, used_names, label):
    source = cap.latest_highres_frame(exclude=used_names)
    if source is None:
        print(f"{label}: no high-resolution frame available")
        return None
    destination.write_bytes(source.read_bytes())
    used_names.add(source.name)
    print(f"{label}: saved {destination}")
    return {
        "file": destination.name,
        "source_frame": source.name,
        "label": label,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


class BurstThread:
    def __init__(self, cap, image_paths, offsets, start_time=None):
        self.cap = cap
        self.image_paths = image_paths
        self.offsets = offsets
        self.start_time = start_time or time.monotonic()
        self.used_names = set()
        self.records = []
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def join(self):
        self.thread.join()

    def capture_unique(self, destination, label):
        with self.lock:
            return capture_latest_highres(
                self.cap,
                destination,
                self.used_names,
                label,
            )

    def add_record(self, record, offset_seconds=None):
        if record is None:
            return None
        if offset_seconds is not None:
            record["offset_seconds"] = round(offset_seconds, 3)
        self.records.append(record)
        return record

    def _run(self):
        for index, destination in enumerate(self.image_paths):
            target = self.start_time + self.offsets[index]
            while time.monotonic() < target:
                time.sleep(0.01)
            label = f"timed still {index + 2}"
            record = self.capture_unique(destination, label)
            self.add_record(record, time.monotonic() - self.start_time)


def compute_speed(lines, line1_frame, line2_frame, fps, line1_time, line2_time, max_valid_speed):
    frame_travel_time = None
    frame_speed = None
    if line2_frame is not None and line2_frame > line1_frame and fps > 0:
        frame_travel_time = (line2_frame - line1_frame) / float(fps)
        if frame_travel_time > 0:
            frame_speed = lines["distance_metres"] / frame_travel_time * 3.6

    wall_travel_time = None
    wall_speed = None
    if line2_time is not None and line2_time > line1_time:
        wall_travel_time = line2_time - line1_time
        wall_speed = lines["distance_metres"] / wall_travel_time * 3.6

    rejected = (
        frame_speed is not None
        and max_valid_speed is not None
        and frame_speed > max_valid_speed
    )
    return {
        "speed_kmh": None if rejected else frame_speed,
        "raw_speed_kmh": frame_speed,
        "wall_clock_speed_kmh": wall_speed,
        "frame_travel_time_seconds": frame_travel_time,
        "wall_travel_time_seconds": wall_travel_time,
        "speed_rejected": rejected,
        "speed_rejection_reason": f"speed_above_{max_valid_speed:g}_kmh" if rejected else None,
    }


def write_metadata(path, args, source, line_context, event):
    lines_high = line_context["high_lines"]
    lines_detect = line_context["detect_lines"]
    raw_lines = line_context["raw_lines"]
    payload = {
        "event_id": event["event_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": speed.source_label(source),
        "lines_file": str(line_context["path"]),
        "distance_metres": lines_high["distance_metres"],
        "line_1_y_raw": raw_lines.get("line_a"),
        "line_2_y_raw": raw_lines.get("line_b"),
        "raw_frame_width": raw_lines.get("raw", {}).get("frame_width"),
        "raw_frame_height": raw_lines.get("raw", {}).get("frame_height"),
        "line_1_y_highres": lines_high["line_a"],
        "line_2_y_highres": lines_high["line_b"],
        "line_1_y_detection": lines_detect["line_a"],
        "line_2_y_detection": lines_detect["line_b"],
        "direction": "down" if event["direction"] > 0 else "up",
        "vehicle_detector": args.vehicle_detector,
        "vehicle_classes": sorted(parse_vehicle_classes(args.vehicle_classes)),
        "fps": event["fps"],
        "line1_frame": event["line1_frame"],
        "line2_frame": event.get("line2_frame"),
        "line1_time_monotonic": event["line1_time"],
        "line2_time_monotonic": event.get("line2_time"),
        "stop_reason": event.get("stop_reason"),
        "measured_loop_fps": event.get("measured_loop_fps"),
        "highres_width": event["highres_width"],
        "highres_height": event["highres_height"],
        "detect_width": event["detect_width"],
        "detect_height": event["detect_height"],
        "burst_stills": event.get("burst_records", []),
        "line_b_still": event.get("line_b_record"),
        "final_still": event.get("final_record"),
        **event.get("speed", {}),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Metadata saved: {path}")
    return payload


def copy_event_to_mac(paths, args):
    if args.no_mac_copy:
        return False

    existing_paths = [Path(path) for path in paths if path and Path(path).exists()]
    if not existing_paths:
        print("Mac copy skipped: no still files available yet")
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
        f"mkdir -p {speed.remote_shell_quote(args.mac_dir)}",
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
        "-r",
        *[str(path) for path in existing_paths],
        f"{target}:{args.mac_dir.rstrip('/')}/",
    ]

    for attempt in range(1, args.mac_attempts + 1):
        print(f"Copying plate stills to Mac (attempt {attempt}/{args.mac_attempts})")
        mkdir_ok, mkdir_detail = speed.run_command_capture(mkdir_command, args.mac_timeout)
        if not mkdir_ok:
            print("Mac copy skipped: could not create/access destination folder")
            if mkdir_detail:
                print(f"Mac copy detail: {mkdir_detail}")
        else:
            copy_ok, copy_detail = speed.run_command_capture(copy_command, args.mac_timeout)
            if copy_ok:
                print(f"Copied {len(existing_paths)} plate still path(s) to Mac: {args.mac_dir}")
                return True
            print("Mac copy attempt failed")
            if copy_detail:
                print(f"Mac copy detail: {copy_detail}")

        if attempt < args.mac_attempts:
            time.sleep(args.mac_retry_delay)

    print("Mac copy failed after retries; stills remain on the Pi")
    return False


def discard_event_files(event):
    event_dir = event.get("event_dir")
    if event_dir:
        try:
            event_dir = Path(event_dir)
            if event_dir.exists():
                for child in event_dir.iterdir():
                    child.unlink()
                event_dir.rmdir()
                print("Line B was not crossed; discarded incomplete event folder")
                return
        except OSError as exc:
            print(f"Could not delete incomplete event folder {event_dir}: {exc}")

    removed = 0
    paths = [
        *event.get("burst_paths", []),
        event.get("final_path"),
        event.get("meta_path"),
    ]
    for path in paths:
        if not path:
            continue
        try:
            Path(path).unlink()
            removed += 1
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(f"Could not delete incomplete event file {path}: {exc}")
    print(f"Line B was not crossed; discarded incomplete event ({removed} file(s) removed)")


def probe_fps(cap, subtractor, args):
    start = time.monotonic()
    frames = 0
    first_frame = None
    deadline = start + max(0.1, float(args.fps_probe_seconds))
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.02)
            continue
        if first_frame is None:
            first_frame = frame
        subtractor.apply(frame, learningRate=args.learning_rate)
        frames += 1
    elapsed = max(0.001, time.monotonic() - start)
    measured = frames / elapsed if frames > 1 else float(args.camera_fps)
    print(f"Measured detection-branch FPS: {measured:.2f} ({frames} frames)")
    return measured, first_frame


def near_frame_exit(box, frame_height, direction, margin):
    if box is None:
        return False
    _x, y, _w, h = box
    if direction > 0:
        return y + h >= frame_height - margin
    return y <= margin


def run(args):
    args.burst_offsets = stills.parse_burst_offsets(
        args.burst_offsets,
        args.still_count,
        args.still_interval,
    )
    source = speed.parse_source(args.source)

    stills.plate.wait_for_camera(source, args.camera_wait_seconds)
    speed.apply_v4l2_controls(source, args)
    if args.exposure_settle_seconds > 0:
        print(f"Waiting {args.exposure_settle_seconds:.1f}s for EMEET exposure to settle...")
        time.sleep(args.exposure_settle_seconds)

    cap = stills.GStreamerSplitStillCapture(source, args)
    if not cap.isOpened():
        print(f"Could not open GStreamer capture: {cap.last_error}")
        return 1

    line_context = load_line_context(args, cap)

    print(
        f"High-res branch: {cap.high_width}x{cap.high_height} @ {cap.fps:.1f} fps; "
        f"detection branch: {cap.detect_width}x{cap.detect_height}"
    )
    print_line_context(line_context, cap)
    if args.no_mac_copy:
        print("No Mac copy and no VPS upload in this test script. Speed is printed locally.")
    else:
        print(f"Plate stills will copy to Mac after each event: {args.mac_user}@{args.mac_host}:{args.mac_dir}")

    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=args.bg_history,
        varThreshold=args.bg_threshold,
        detectShadows=args.detect_shadows,
    )
    fps, first_frame = probe_fps(cap, subtractor, args)
    if first_frame is None:
        print("Could not read camera frames during FPS probe")
        cap.release()
        return 1

    for _ in range(max(0, args.warmup_frames)):
        ok, frame = cap.read()
        if not ok:
            print("Camera ended during warmup")
            cap.release()
            return 1
        subtractor.apply(frame, learningRate=args.learning_rate)

    line2_timeout_frames = int(args.line2_timeout_seconds * fps) if args.line2_timeout_seconds > 0 else None
    cooldown_frames = 0
    frame_index = 0
    previous_wait_edge = None
    previous_record_edge = None
    previous_wrong_way_edge = None
    wrong_way_ignore = False
    line1_confirm_count = 0
    line1_candidate_frame = None
    state = "waiting"
    event = None
    burst = None
    vehicle_detector = CarDetector(args)
    last_status = time.monotonic()
    last_calibration_check = time.monotonic()
    fps_window_start = time.monotonic()
    fps_window_frames = 0
    measured_loop_fps = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed; retrying...")
                time.sleep(0.1)
                continue

            frame_index += 1
            fps_window_frames += 1
            now = time.monotonic()
            fps_elapsed = now - fps_window_start
            if fps_elapsed >= args.fps_window_seconds:
                measured_loop_fps = fps_window_frames / fps_elapsed
                fps_window_start = now
                fps_window_frames = 0

            if (
                state == "waiting"
                and now - last_calibration_check >= args.calibration_check_interval
            ):
                line_context = maybe_reload_line_context(args, cap, line_context)
                last_calibration_check = now

            detect_lines = line_context["detect_lines"]
            high_lines = line_context["high_lines"]
            direction = line_context["direction"]
            boxes, motion_box, _mask = speed.detect_motion(
                frame,
                subtractor,
                args,
                line_context["line_top"],
                line_context["line_bottom"],
            )
            if motion_box and not speed.motion_box_is_vehicle_like(motion_box, frame.shape, args):
                motion_box = None

            current_edge = speed.leading_edge(motion_box, direction) if motion_box else None
            wrong_way_edge = speed.leading_edge(motion_box, -direction) if motion_box else None
            if event is not None:
                event["measured_loop_fps"] = measured_loop_fps

            if state == "waiting":
                if cooldown_frames > 0:
                    cooldown_frames -= 1
                crossed_line_b_first = (
                    motion_box
                    and speed.edge_crossed_line(
                        previous_wrong_way_edge,
                        wrong_way_edge,
                        detect_lines["line_b"],
                        -direction,
                        args.line_margin,
                    )
                )
                if crossed_line_b_first:
                    wrong_way_ignore = True
                    line1_confirm_count = 0
                    line1_candidate_frame = None
                    print("Line B crossed before Line A; ignoring object until motion clears")

                if wrong_way_ignore:
                    if not motion_box:
                        wrong_way_ignore = False
                        previous_wait_edge = None
                        previous_wrong_way_edge = None
                        print("Wrong-way object cleared; waiting for Line A")
                    elif wrong_way_edge is not None:
                        previous_wrong_way_edge = wrong_way_edge

                    if current_edge is not None:
                        previous_wait_edge = current_edge
                    elif not motion_box:
                        previous_wait_edge = None
                    continue

                crossed_line_1 = (
                    cooldown_frames <= 0
                    and motion_box
                    and speed.edge_crossed_line(
                        previous_wait_edge,
                        current_edge,
                        detect_lines["line_a"],
                        direction,
                        args.line_margin,
                    )
                )
                already_between_lines = (
                    args.start_if_already_past_line_a
                    and cooldown_frames <= 0
                    and motion_box
                    and previous_wait_edge is None
                    and speed.edge_past_line(
                        current_edge,
                        detect_lines["line_a"],
                        direction,
                        args.line_margin,
                    )
                    and not speed.edge_past_line(
                        current_edge,
                        detect_lines["line_b"],
                        direction,
                        args.line_margin,
                    )
                )
                if crossed_line_1 or already_between_lines:
                    vehicle_confirmed = vehicle_detector.confirm(frame, motion_box, frame_index, args)
                    if vehicle_confirmed:
                        line1_confirm_count = 1
                        line1_candidate_frame = frame_index
                        if already_between_lines:
                            print(
                                "Vehicle first seen already past Line A but before Line B; "
                                "starting event from current frame"
                            )
                    else:
                        line1_confirm_count = 0
                        line1_candidate_frame = None
                        print("Line A motion ignored: no car confirmed")
                elif (
                    line1_confirm_count
                    and motion_box
                    and speed.edge_past_line(
                        current_edge,
                        detect_lines["line_a"],
                        direction,
                        args.line_margin,
                    )
                    and vehicle_detector.confirm(frame, motion_box, frame_index, args)
                ):
                    line1_confirm_count += 1
                elif not motion_box:
                    line1_confirm_count = 0
                    line1_candidate_frame = None

                confirmed_line_1 = line1_confirm_count >= args.line1_confirm_frames
                if confirmed_line_1:
                    event_id, event_dir, burst_paths, final_path, meta_path = make_event_paths(args, source)
                    event_start_time = time.monotonic()
                    line_a_path = burst_paths[0] if burst_paths else None
                    burst = BurstThread(
                        cap,
                        burst_paths[1:],
                        args.burst_offsets[1:],
                        start_time=event_start_time,
                    )
                    line_a_record = None
                    if line_a_path is not None:
                        line_a_record = burst.capture_unique(line_a_path, "line A still")
                        burst.add_record(line_a_record, 0.0)
                    burst.start()
                    event = {
                        "event_id": event_id,
                        "event_dir": event_dir,
                        "burst_paths": burst_paths,
                        "final_path": final_path,
                        "meta_path": meta_path,
                        "line1_frame": line1_candidate_frame or frame_index,
                        "line1_time": event_start_time,
                        "line2_frame": None,
                        "line2_time": None,
                        "direction": direction,
                        "vehicle_extent_pixels": motion_box[3],
                        "fps": fps,
                        "measured_loop_fps": measured_loop_fps,
                        "highres_width": cap.high_width,
                        "highres_height": cap.high_height,
                        "detect_width": cap.detect_width,
                        "detect_height": cap.detect_height,
                        "line_a_record": line_a_record,
                    }
                    previous_record_edge = current_edge
                    state = "recording"
                    print(
                        f"Line A crossed. Captured first still and tracking event {event_id} "
                        f"({len(burst_paths) + 1} stills into {event_dir})"
                    )
                    line1_confirm_count = 0
                    line1_candidate_frame = None

                if current_edge is not None:
                    previous_wait_edge = current_edge
                elif not motion_box:
                    previous_wait_edge = None

                if wrong_way_edge is not None:
                    previous_wrong_way_edge = wrong_way_edge
                elif not motion_box:
                    previous_wrong_way_edge = None

            elif state == "recording":
                if motion_box:
                    event["vehicle_extent_pixels"] = max(
                        event["vehicle_extent_pixels"],
                        motion_box[3],
                    )
                    if event["line2_frame"] is None and speed.edge_crossed_line(
                        previous_record_edge,
                        current_edge,
                        detect_lines["line_b"],
                        direction,
                        args.line_margin,
                    ):
                        event["line2_frame"] = frame_index
                        event["line2_time"] = time.monotonic()
                        event["speed"] = compute_speed(
                            high_lines,
                            event["line1_frame"],
                            event["line2_frame"],
                            fps,
                            event["line1_time"],
                            event["line2_time"],
                            args.max_valid_speed_kmh,
                        )
                        raw_speed = event["speed"].get("raw_speed_kmh")
                        speed_kmh = event["speed"].get("speed_kmh")
                        if event["speed"].get("speed_rejected"):
                            print(
                                f"Line B crossed. Rejected speed {raw_speed:.1f} km/h "
                                f"({event['speed'].get('speed_rejection_reason')})"
                            )
                        elif speed_kmh is not None:
                            print(f"Line B crossed. Estimated speed: {speed_kmh:.1f} km/h")
                        else:
                            print("Line B crossed. Speed unavailable")
                        line_b_record = (
                            burst.capture_unique(event["final_path"], "line B still")
                            if burst
                            else capture_latest_highres(cap, event["final_path"], set(), "line B still")
                        )
                        event["line_b_record"] = line_b_record
                        event["final_record"] = line_b_record
                        event["stop_reason"] = "line_b_crossed"

                    previous_record_edge = current_edge

                timed_out = (
                    event["line2_frame"] is None
                    and line2_timeout_frames is not None
                    and frame_index - event["line1_frame"] >= line2_timeout_frames
                )
                if timed_out:
                    event["stop_reason"] = "line_2_timeout"

                if event.get("final_record") is not None or timed_out:
                    if burst:
                        burst.join()
                        event["burst_records"] = burst.records
                    if timed_out and event.get("line2_frame") is None and not args.keep_incomplete_events:
                        discard_event_files(event)
                    else:
                        write_metadata(event["meta_path"], args, source, line_context, event)
                        copy_event_to_mac(
                            [
                                event.get("event_dir"),
                            ],
                            args,
                        )
                    state = "waiting"
                    event = None
                    burst = None
                    previous_wait_edge = None
                    previous_record_edge = None
                    previous_wrong_way_edge = None
                    wrong_way_ignore = False
                    cooldown_frames = int(args.cooldown_seconds * fps)
                    if args.single_event:
                        break

            if now - last_status >= args.status_interval:
                fps_text = f"{measured_loop_fps:.1f}" if measured_loop_fps else "measuring"
                edge_text = "none" if current_edge is None else str(int(current_edge))
                print(
                    "EMEET speed/plate running: "
                    f"loop_fps={fps_text}, frames_seen={frame_index}, state={state}, "
                    f"motion={'yes' if motion_box else 'no'}, edge={edge_text}, "
                    f"line_a={detect_lines['line_a']}, line_b={detect_lines['line_b']}, "
                    f"detector={vehicle_detector.mode}"
                )
                last_status = now

    except KeyboardInterrupt:
        print("Stopping EMEET speed/plate test...")
    finally:
        if burst:
            burst.join()
        cap.release()

    return 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Emeet speed test with GStreamer high-res still branch and car-only triggering."
    )
    parser.add_argument("source", nargs="?", default="0")
    parser.add_argument(
        "--lines",
        default="auto",
        help="Line calibration JSON path, or 'auto' to use/reload the newest lines file.",
    )
    parser.add_argument("--line-order", choices=["far-to-near", "near-to-far", "file"], default="far-to-near")
    parser.add_argument("--queue-dir", default=QUEUE_DIR)
    parser.add_argument("--single-event", action="store_true")

    parser.add_argument("--camera-width", type=int, default=3840)
    parser.add_argument("--camera-height", type=int, default=2160)
    parser.add_argument("--camera-fps", type=float, default=30.0)
    parser.add_argument("--camera-controls", default=EMEET_EXPOSURE_CONTROLS)
    parser.add_argument("--exposure-time", type=int)
    parser.add_argument("--gain", type=int)
    parser.add_argument("--exposure-settle-seconds", type=float, default=2.0)
    parser.add_argument("--camera-wait-seconds", type=float, default=20.0)
    parser.add_argument("--detect-width", type=int, default=1280)
    parser.add_argument("--highres-buffer-frames", type=int, default=240)
    parser.add_argument("--fps-probe-seconds", type=float, default=3.0)
    parser.add_argument("--fps-window-seconds", type=float, default=2.0)

    parser.add_argument(
        "--burst-offsets",
        default="",
        help="Offsets for Line-A/timed stills. Blank uses --still-count and --still-interval.",
    )
    parser.add_argument(
        "--still-count",
        type=int,
        default=14,
        help="Line-A/timed still count before the Line-B still. Default gives 15 total stills.",
    )
    parser.add_argument("--still-interval", type=float, default=0.15)
    parser.add_argument("--exit-margin-pixels", type=int, default=80)

    parser.add_argument("--max-valid-speed-kmh", type=float, default=100.0)
    parser.add_argument("--line2-timeout-seconds", type=float, default=6.0)
    parser.add_argument(
        "--keep-incomplete-events",
        action="store_true",
        help="Keep/copy Line-A-only events even when Line B is not crossed.",
    )
    parser.add_argument("--cooldown-seconds", type=float, default=0.5)
    parser.add_argument("--line-band-padding", type=int, default=160)
    parser.add_argument("--line-margin", type=int, default=5)
    parser.add_argument("--line1-confirm-frames", type=int, default=1)
    parser.add_argument(
        "--start-if-already-past-line-a",
        action="store_true",
        help="Start an event if the first detected car frame is already between Line A and Line B.",
    )
    parser.add_argument("--calibration-check-interval", type=float, default=1.0)

    parser.add_argument("--min-contour-area", type=float, default=1500.0)
    parser.add_argument("--min-box-width", type=int, default=25)
    parser.add_argument("--min-box-height", type=int, default=8)
    parser.add_argument("--min-vehicle-area-ratio", type=float, default=0.002)
    parser.add_argument("--min-vehicle-width-ratio", type=float, default=0.04)
    parser.add_argument("--min-vehicle-aspect", type=float, default=0.45)
    parser.add_argument("--vehicle-roi-left", type=float, default=0.0)
    parser.add_argument("--vehicle-roi-right", type=float, default=1.0)
    parser.add_argument("--vehicle-detector", choices=["opencv-dnn", "shape", "none"], default="opencv-dnn")
    parser.add_argument("--vehicle-classes", default="car")
    parser.add_argument("--vehicle-model", default=speed.DEFAULT_VEHICLE_MODEL)
    parser.add_argument("--vehicle-config", default=speed.DEFAULT_VEHICLE_CONFIG)
    parser.add_argument("--vehicle-dnn-confidence", type=float, default=0.4)
    parser.add_argument("--vehicle-dnn-cache-frames", type=int, default=6)
    parser.add_argument("--vehicle-crop-padding", type=float, default=0.6)
    parser.add_argument("--box-mode", choices=["union", "largest"], default="largest")
    parser.add_argument("--mask-threshold", type=int, default=200)
    parser.add_argument("--bg-history", type=int, default=120)
    parser.add_argument("--bg-threshold", type=float, default=24.0)
    parser.add_argument("--learning-rate", type=float, default=-1.0)
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--detect-shadows", action="store_true")
    parser.add_argument("--status-interval", type=float, default=4.0)
    parser.add_argument("--no-mac-copy", action="store_true", help="Disable copying stills/metadata to the Mac.")
    parser.add_argument("--mac-user", default=speed.MAC_BACKUP_USER)
    parser.add_argument("--mac-host", default=speed.MAC_BACKUP_HOST)
    parser.add_argument("--mac-port", type=int, default=speed.MAC_BACKUP_PORT)
    parser.add_argument("--mac-dir", default=speed.MAC_BACKUP_DIR)
    parser.add_argument("--mac-timeout", type=int, default=180)
    parser.add_argument("--mac-attempts", type=int, default=3)
    parser.add_argument("--mac-retry-delay", type=float, default=3.0)
    return parser.parse_args()


def main():
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
