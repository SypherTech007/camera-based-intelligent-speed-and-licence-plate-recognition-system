#!/usr/bin/env python3
import argparse
import json
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import motion_clip_sender as shared
import plate_zone_sender as plate


QUEUE_DIR = "plate_still_queue"
SENT_DIR = "plate_still_sent"
EMEET_PLATE_EXPOSURE_CONTROLS = (
    "auto_exposure=1,"
    "exposure_time_absolute=5,"
    "white_balance_automatic=1,"
    "gain=0,"
    "power_line_frequency=1,"
    "backlight_compensation=1,"
    "brightness=0,"
    "contrast=128,"
    "gamma=128,"
    "saturation=128,"
    "focus_automatic_continuous=1,"
    "zoom_absolute=100"
)


def parse_source(value):
    if value is None:
        return 0
    try:
        return int(value)
    except ValueError:
        return value


def source_label(source):
    return plate.source_label(source)


def camera_device_for_source(source):
    if isinstance(source, int):
        return f"/dev/video{source}"
    if isinstance(source, str) and source.startswith("/dev/video"):
        return source
    return None


class GStreamerSplitStillCapture:
    def __init__(self, source, args):
        self.source = source
        self.device = camera_device_for_source(source)
        self.high_width = int(args.camera_width or 3840)
        self.high_height = int(args.camera_height or 2160)
        self.fps = float(args.camera_fps or 30.0)
        self.detect_width = int(args.detect_width or 1280)
        self.detect_width = max(160, min(self.detect_width, self.high_width))
        self.detect_height = max(1, int(round(self.high_height * (self.detect_width / float(self.high_width)))))
        self.frame_bytes = self.detect_width * self.detect_height * 3
        self.highres_dir = (
            Path(args.queue_dir)
            / ".highres_frames"
            / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        )
        self.proc = None
        self.stderr_thread = None
        self.last_error = ""
        self.opened = False
        self._start(args)

    def _start(self, args):
        if not self.device:
            self.last_error = "No /dev/video device for source"
            return
        if shutil.which("gst-launch-1.0") is None:
            self.last_error = "gst-launch-1.0 is not installed"
            return

        self.highres_dir.mkdir(parents=True, exist_ok=True)
        highres_pattern = str(self.highres_dir / "frame_%08d.jpg")
        pipeline = [
            "gst-launch-1.0",
            "-q",
            "v4l2src",
            f"device={self.device}",
            "!",
            (
                "image/jpeg,"
                f"width={self.high_width},height={self.high_height},"
                f"framerate={int(round(self.fps))}/1"
            ),
            "!",
            "tee",
            "name=t",
            "t.",
            "!",
            "queue",
            "leaky=downstream",
            "max-size-buffers=60",
            "!",
            "multifilesink",
            "next-file=buffer",
            f"max-files={int(args.highres_buffer_frames)}",
            f"location={highres_pattern}",
            "sync=false",
            "t.",
            "!",
            "queue",
            "leaky=downstream",
            "max-size-buffers=2",
            "!",
            "jpegdec",
            "!",
            "videoscale",
            "!",
            "videoconvert",
            "!",
            f"video/x-raw,format=BGR,width={self.detect_width},height={self.detect_height}",
            "!",
            "fdsink",
            "fd=1",
            "sync=false",
        ]
        self.proc = subprocess.Popen(
            pipeline,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self.stderr_thread.start()
        self.opened = True
        print(
            "GStreamer split still capture: "
            f"{self.high_width}x{self.high_height} MJPEG saved as high-res JPEG frames; "
            f"{self.detect_width}x{self.detect_height} BGR sent to Python detection."
        )

    def _drain_stderr(self):
        if self.proc is None or self.proc.stderr is None:
            return
        for raw_line in self.proc.stderr:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                self.last_error = line
                if "ERROR" in line or "WARNING" in line:
                    print(f"GStreamer: {line}")

    def isOpened(self):
        return bool(self.opened and self.proc is not None and self.proc.poll() is None)

    def read(self):
        if not self.isOpened() or self.proc.stdout is None:
            return False, None
        data = bytearray()
        while len(data) < self.frame_bytes:
            chunk = self.proc.stdout.read(self.frame_bytes - len(data))
            if not chunk:
                self.opened = False
                return False, None
            data.extend(chunk)
        frame = np.frombuffer(data, dtype=np.uint8).reshape((self.detect_height, self.detect_width, 3))
        return True, frame.copy()

    def latest_highres_frame(self, min_age_seconds=0.04, exclude=None):
        exclude = exclude or set()
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            now = time.time()
            candidates = []
            for path in self.highres_dir.glob("frame_*.jpg"):
                if path.name in exclude:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                if stat.st_size <= 0:
                    continue
                if now - stat.st_mtime < min_age_seconds:
                    continue
                candidates.append((stat.st_mtime, path))
            if candidates:
                return max(candidates, key=lambda item: item[0])[1]
            time.sleep(0.02)
        return None

    def capture_still_burst(self, image_paths, args):
        saved = []
        used = set()
        start = time.monotonic()
        for index, destination in enumerate(image_paths):
            target = start + args.burst_offsets[index]
            while time.monotonic() < target:
                time.sleep(0.01)
            source = self.latest_highres_frame(exclude=used)
            if source is None:
                raise RuntimeError("Could not find a high-resolution JPEG frame from GStreamer")
            shutil.copy2(source, destination)
            used.add(source.name)
            saved.append(
                {
                    "file": destination.name,
                    "source_frame": source.name,
                    "offset_seconds": round(time.monotonic() - start, 3),
                }
            )
        return saved

    def release(self):
        self.opened = False
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
            self.proc = None
        shutil.rmtree(self.highres_dir, ignore_errors=True)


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
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fourcc_value = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    fourcc = "".join(chr((fourcc_value >> 8 * index) & 0xFF) for index in range(4))
    return width, height, fps, fourcc.strip()


def resize_for_detection(frame, detect_width):
    if detect_width <= 0 or frame.shape[1] <= detect_width:
        return frame
    ratio = detect_width / float(frame.shape[1])
    height = max(1, int(round(frame.shape[0] * ratio)))
    return cv2.resize(frame, (detect_width, height), interpolation=cv2.INTER_AREA)


def frame_roi(frame):
    return {"x1": 0, "y1": 0, "x2": frame.shape[1], "y2": frame.shape[0]}


def parse_burst_offsets(value, fallback_count, fallback_interval):
    if value:
        offsets = []
        for item in value.replace(",", " ").split():
            offsets.append(float(item))
    else:
        offsets = [index * float(fallback_interval) for index in range(max(1, int(fallback_count)))]

    if not offsets:
        raise ValueError("At least one still offset is required.")
    if offsets[0] < 0:
        raise ValueError("Still offsets cannot be negative.")
    if any(offsets[index] < offsets[index - 1] for index in range(1, len(offsets))):
        raise ValueError("Still offsets must be in ascending order.")
    return offsets


def make_event_paths(args, source):
    queue_dir = Path(args.queue_dir)
    queue_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    label = f"platecam{source}" if isinstance(source, int) else Path(str(source)).stem
    label = "".join(char if char.isalnum() or char in "-_" else "_" for char in label)
    stem = f"{label}_{timestamp}"
    event_dir = queue_dir / stem
    event_dir.mkdir(parents=True, exist_ok=True)
    image_paths = [event_dir / f"{stem}_{index}.jpg" for index in range(1, len(args.burst_offsets) + 1)]
    meta_path = event_dir / f"{stem}.json"
    return stem, image_paths, meta_path


def save_jpeg(path, frame, quality):
    ok = cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"Could not write still: {path}")


def capture_still_burst(cap, first_frame, image_paths, args):
    saved = []
    start = time.monotonic()
    frame = first_frame
    for index, path in enumerate(image_paths):
        target = start + args.burst_offsets[index]
        frame = first_frame
        while time.monotonic() < target:
            ok, next_frame = plate.read_frame(cap, retries=1, delay_seconds=0.0)
            if ok:
                frame = next_frame
            else:
                time.sleep(0.01)
        save_jpeg(path, frame, args.jpeg_quality)
        saved.append({"file": path.name, "offset_seconds": round(time.monotonic() - start, 3)})
    return saved


def write_metadata(meta_path, args, source, event_id, image_paths, stills, event, gps_reader):
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "event_folder": meta_path.parent.name,
        "event_type": "plate_still_burst",
        "source": source_label(source),
        "camera_role": "plate",
        "image_files": [path.name for path in image_paths],
        "stills": stills,
        "still_count": len(image_paths),
        "burst_offsets_seconds": args.burst_offsets,
        "capture_width": event["capture_width"],
        "capture_height": event["capture_height"],
        "driver_fps": event["driver_fps"],
        "measured_loop_fps": event.get("measured_loop_fps"),
        "detect_width": event["detect_width"],
        "detect_height": event["detect_height"],
        "vehicle_detector": args.vehicle_detector,
        "vehicle_label": event.get("vehicle_label"),
        "vehicle_confidence": event.get("vehicle_confidence"),
        "motion_score": event.get("motion_score"),
        "require_motion": args.require_motion,
    }
    if gps_reader is not None:
        payload.update(gps_reader.snapshot())

    with meta_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    return payload


def run_command(command, timeout):
    try:
        result = subprocess.run(
            command,
            check=False,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s"
    output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
    return result.returncode == 0, output


def copy_files_to_mac(paths, args):
    if args.no_mac_copy:
        return False

    target = f"{args.mac_user}@{args.mac_host}"
    event_folder = paths[0].parent.name if paths else "plate_event"
    remote_dir = f"{args.mac_dir.rstrip('/')}/{event_folder}"
    mkdir_command = [
        "ssh",
        "-p",
        str(args.mac_port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        target,
        f"mkdir -p {shared.remote_shell_quote(remote_dir)}",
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
        "IPQoS=throughput",
        *[str(path) for path in paths],
        f"{target}:{remote_dir.rstrip('/')}/",
    ]

    for attempt in range(1, args.mac_attempts + 1):
        print(f"Copying plate stills to Mac (attempt {attempt}/{args.mac_attempts})")
        mkdir_ok, mkdir_detail = run_command(mkdir_command, args.mac_timeout)
        if not mkdir_ok:
            print("Mac copy skipped: could not create/access destination folder")
            if mkdir_detail:
                print(f"Mac copy detail: {mkdir_detail}")
        else:
            copy_ok, copy_detail = run_command(copy_command, args.mac_timeout)
            if copy_ok:
                print(f"Mac transfer complete: {remote_dir}")
                return True
            print("Mac copy attempt failed")
            if copy_detail:
                print(f"Mac copy detail: {copy_detail}")
        if attempt < args.mac_attempts:
            time.sleep(args.mac_retry_delay)

    print("Mac copy failed after retries; stills remain queued on the Pi.")
    return False


def move_event_to_sent(paths, sent_dir):
    if not paths:
        return []

    event_dir = paths[0].parent
    if event_dir.exists() and all(path.parent == event_dir for path in paths):
        sent_dir.mkdir(parents=True, exist_ok=True)
        destination = sent_dir / event_dir.name
        suffix = 1
        while destination.exists():
            destination = sent_dir / f"{event_dir.name}_{suffix}"
            suffix += 1
        shutil.move(str(event_dir), destination)
        return [destination]

    return shared.move_to_sent(paths, sent_dir)


def transfer_worker(work_queue, args):
    sent_dir = Path(args.sent_dir)
    sent_dir.mkdir(parents=True, exist_ok=True)
    while True:
        item = work_queue.get()
        if item is None:
            work_queue.task_done()
            return
        paths = item
        try:
            if copy_files_to_mac(paths, args):
                moved = move_event_to_sent(paths, sent_dir)
                print("Moved copied plate stills to sent folder:")
                for path in moved:
                    print(f"  {path}")
        finally:
            work_queue.task_done()


def detect_motion(subtractor, frame, args):
    mask = subtractor.apply(frame, learningRate=args.learning_rate)
    _, mask = cv2.threshold(mask, args.mask_threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_area = 0.0
    for contour in contours:
        best_area = max(best_area, float(cv2.contourArea(contour)))
    return best_area


def run(args):
    args.burst_offsets = parse_burst_offsets(args.burst_offsets, args.still_count, args.still_interval)
    args.jpeg_quality = max(50, min(100, int(args.jpeg_quality)))
    source = parse_source(args.source)
    plate.wait_for_camera(source, args.camera_wait_seconds)

    if args.camera_controls:
        shared.apply_v4l2_controls(source, args)
        if args.exposure_settle_seconds > 0:
            print(f"Waiting {args.exposure_settle_seconds:.1f}s for camera exposure to settle...")
            time.sleep(args.exposure_settle_seconds)

    if args.capture_backend == "gstreamer":
        cap = GStreamerSplitStillCapture(source, args)
    else:
        cap = open_capture(source, args)
    if not cap.isOpened():
        print(f"Could not open source: {source_label(source)}")
        if getattr(cap, "last_error", ""):
            print(f"Capture error: {cap.last_error}")
        return 1

    if isinstance(cap, GStreamerSplitStillCapture):
        width, height, driver_fps, fourcc = cap.high_width, cap.high_height, cap.fps, "MJPG"
    else:
        width, height, driver_fps, fourcc = capture_description(cap)
    print(f"High-res capture mode: {width}x{height} @ {driver_fps:.1f} fps fourcc={fourcc!r}")
    print(
        f"Detection frame: width={args.detect_width}; "
        f"stills saved full-size at JPEG quality {args.jpeg_quality}"
    )
    print(f"Still burst offsets: {', '.join(f'{offset:.2f}s' for offset in args.burst_offsets)}")

    for _index in range(max(0, args.warmup_frames)):
        ok, frame = plate.read_frame(cap, retries=2, delay_seconds=0.01)
        if not ok:
            print("Camera warmup could not read frames")
            cap.release()
            return 1

    detector = plate.VehicleBoxDetector(args)
    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=args.bg_history,
        varThreshold=args.bg_threshold,
        detectShadows=False,
    )
    gps_reader = shared.build_gps_reader(args)
    if gps_reader is not None:
        gps_reader.start()

    transfers = queue.Queue()
    worker = threading.Thread(target=transfer_worker, args=(transfers, args), daemon=True)
    worker.start()

    frame_count = 0
    confirm_count = 0
    last_event_time = 0.0
    last_status_time = time.monotonic()
    fps_window_start = time.monotonic()
    fps_window_frames = 0
    measured_loop_fps = None
    run_started = time.monotonic()
    test_event_done = False

    try:
        while True:
            ok, frame = plate.read_frame(cap, retries=2, delay_seconds=0.0)
            if not ok:
                print("Camera frame read failed; retrying...")
                time.sleep(0.2)
                continue

            frame_count += 1
            fps_window_frames += 1
            now = time.monotonic()
            elapsed = now - fps_window_start
            if elapsed >= 2.0:
                measured_loop_fps = fps_window_frames / elapsed
                fps_window_start = now
                fps_window_frames = 0

            detection = None
            motion_score = 0.0
            detect_frame = None
            if frame_count % max(1, args.detect_every_frames) == 0:
                detect_frame = resize_for_detection(frame, args.detect_width)
                roi = frame_roi(detect_frame)
                motion_score = detect_motion(subtractor, detect_frame, args)
                motion_ok = motion_score >= args.motion_area
                if args.vehicle_detector == "motion":
                    detection = {
                        "label": "motion",
                        "confidence": 1.0 if motion_ok else 0.0,
                        "source": "motion",
                    } if motion_ok else None
                else:
                    candidates = detector.detect(detect_frame, roi, args)
                    detection = plate.choose_primary_detection(candidates)

                forced_test_event = (
                    args.test_event_after_seconds > 0
                    and not test_event_done
                    and now - run_started >= args.test_event_after_seconds
                )
                if forced_test_event:
                    detection = {"label": "forced-test", "confidence": 1.0, "source": "test"}
                    confirm_count = args.confirm_frames
                    print("Forced test event: capturing a still burst now.")

                if detection and (forced_test_event or motion_ok or not args.require_motion):
                    confirm_count += 1
                    print(
                        "Vehicle detected: "
                        f"{detection['label']} conf={detection['confidence']:.2f} "
                        f"motion={motion_score:.0f} confirm={confirm_count}/{args.confirm_frames}"
                    )
                else:
                    if motion_ok and frame_count % args.motion_print_frames == 0:
                        print(f"Motion detected but no vehicle confirmed: motion={motion_score:.0f}")
                    if detection and not motion_ok and frame_count % args.motion_print_frames == 0:
                        print(
                            "Vehicle-like object seen without enough motion: "
                            f"{detection['label']} conf={detection['confidence']:.2f} motion={motion_score:.0f}"
                        )
                    confirm_count = 0

                cooled_down = now - last_event_time >= args.cooldown_seconds
                if detection and confirm_count >= args.confirm_frames and cooled_down:
                    event_id, image_paths, meta_path = make_event_paths(args, source)
                    print(
                        f"Plate event {event_id}: saving {len(image_paths)} stills "
                        f"at offsets {', '.join(f'{offset:.2f}s' for offset in args.burst_offsets)}"
                    )
                    if isinstance(cap, GStreamerSplitStillCapture):
                        stills = cap.capture_still_burst(image_paths, args)
                    else:
                        stills = capture_still_burst(cap, frame, image_paths, args)
                    event = {
                        "capture_width": int(width),
                        "capture_height": int(height),
                        "driver_fps": float(driver_fps),
                        "measured_loop_fps": measured_loop_fps,
                        "detect_width": int(detect_frame.shape[1]),
                        "detect_height": int(detect_frame.shape[0]),
                        "vehicle_label": detection["label"],
                        "vehicle_confidence": float(detection["confidence"]),
                        "motion_score": float(motion_score),
                    }
                    write_metadata(meta_path, args, source, event_id, image_paths, stills, event, gps_reader)
                    print(f"Queued plate still burst for Mac copy: {meta_path}")
                    transfers.put([*image_paths, meta_path])
                    last_event_time = time.monotonic()
                    if forced_test_event:
                        test_event_done = True
                    confirm_count = 0
                    if args.single_event:
                        break

            if now - last_status_time >= args.status_interval:
                fps_text = f"{measured_loop_fps:.1f}" if measured_loop_fps else "measuring"
                print(
                    "Plate still sender running: "
                    f"loop_fps={fps_text}, frames={frame_count}, queue={transfers.qsize()}"
                )
                last_status_time = now

    except KeyboardInterrupt:
        print("Stopping plate still sender...")
    finally:
        cap.release()
        transfers.put(None)
        transfers.join()
        if gps_reader is not None:
            gps_reader.stop()

    return 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture high-resolution EMEET still bursts when a moving vehicle is detected."
    )
    parser.add_argument("source", nargs="?", default="0")
    parser.add_argument("--capture-backend", choices=["gstreamer", "opencv"], default="gstreamer")
    parser.add_argument("--camera-width", type=int, default=3840)
    parser.add_argument("--camera-height", type=int, default=2160)
    parser.add_argument("--camera-fps", type=float, default=30.0)
    parser.add_argument("--camera-fourcc", default="MJPG")
    parser.add_argument(
        "--camera-controls",
        default=EMEET_PLATE_EXPOSURE_CONTROLS,
        help="Comma-separated v4l2 controls applied before capture starts. Pass an empty string to keep current/factory camera settings.",
    )
    parser.add_argument("--exposure-time", type=int)
    parser.add_argument("--gain", type=int)
    parser.add_argument(
        "--exposure-settle-seconds",
        type=float,
        default=2.0,
        help="Seconds to wait after applying camera controls before opening the capture pipeline.",
    )
    parser.add_argument("--camera-wait-seconds", type=float, default=20.0)
    parser.add_argument("--queue-dir", default=QUEUE_DIR)
    parser.add_argument("--sent-dir", default=SENT_DIR)
    parser.add_argument("--detect-width", type=int, default=1280)
    parser.add_argument(
        "--highres-buffer-frames",
        type=int,
        default=180,
        help="Number of high-resolution JPEG frames GStreamer keeps on disk for still extraction.",
    )
    parser.add_argument("--detect-every-frames", type=int, default=3)
    parser.add_argument("--vehicle-detector", choices=["yolo-onnx", "opencv-dnn", "motion"], default="opencv-dnn")
    parser.add_argument("--vehicle-model", default=shared.DEFAULT_VEHICLE_MODEL)
    parser.add_argument("--vehicle-config", default=shared.DEFAULT_VEHICLE_CONFIG)
    parser.add_argument("--vehicle-confidence", type=float, default=0.45)
    parser.add_argument("--yolo-model", default=plate.DEFAULT_YOLO_ONNX_MODEL)
    parser.add_argument("--yolo-imgsz", type=int, default=320)
    parser.add_argument("--yolo-nms-threshold", type=float, default=0.45)
    parser.add_argument("--require-motion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--motion-area", type=float, default=900.0)
    parser.add_argument("--motion-print-frames", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=-1.0)
    parser.add_argument("--mask-threshold", type=int, default=220)
    parser.add_argument("--bg-history", type=int, default=160)
    parser.add_argument("--bg-threshold", type=float, default=28.0)
    parser.add_argument("--confirm-frames", type=int, default=2)
    parser.add_argument("--cooldown-seconds", type=float, default=4.0)
    parser.add_argument(
        "--burst-offsets",
        default="0,0.25,0.5,1.0,1.5",
        help="Comma/space-separated still capture offsets in seconds after trigger.",
    )
    parser.add_argument("--still-count", type=int, default=5, help="Fallback count when --burst-offsets is empty.")
    parser.add_argument("--still-interval", type=float, default=0.25, help="Fallback interval when --burst-offsets is empty.")
    parser.add_argument("--jpeg-quality", type=int, default=98)
    parser.add_argument("--warmup-frames", type=int, default=12)
    parser.add_argument("--status-interval", type=float, default=4.0)
    parser.add_argument("--single-event", action="store_true")
    parser.add_argument(
        "--test-event-after-seconds",
        type=float,
        default=0.0,
        help="Force one still burst after N seconds for camera/pipeline testing.",
    )
    parser.add_argument("--mac-user", default="sypher")
    parser.add_argument("--mac-host", default="100.106.23.11")
    parser.add_argument("--mac-port", type=int, default=2222)
    parser.add_argument("--mac-dir", default="/Users/sypher/Desktop/PI")
    parser.add_argument("--no-mac-copy", action="store_true")
    parser.add_argument("--mac-attempts", type=int, default=3)
    parser.add_argument("--mac-retry-delay", type=float, default=3.0)
    parser.add_argument("--mac-timeout", type=float, default=90.0)
    parser.add_argument("--no-gps", action="store_true")
    parser.add_argument("--gps-mode", choices=["auto", "nmea", "sim7600"], default="auto")
    parser.add_argument("--gps-device", default="auto")
    parser.add_argument("--gps-baud", type=int, default=9600)
    parser.add_argument("--gps-at-port", default="auto")
    return parser.parse_args()


def main():
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
