import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
INCOMING_DIR = BASE_DIR / "incoming_videos"
PROCESSING_DIR = BASE_DIR / "processing_videos"
PROCESSED_DIR = BASE_DIR / "processed_videos"
FAILED_DIR = BASE_DIR / "failed_videos"
PYTHON = BASE_DIR / "venv" / "bin" / "python3"
PIPELINE = BASE_DIR / "live_pipeline.py"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def stable_file(path, checks=2, delay=1.0):
    if not path.exists() or path.stat().st_size <= 0:
        return False

    previous = path.stat().st_size
    for _ in range(checks):
        time.sleep(delay)
        if not path.exists():
            return False
        current = path.stat().st_size
        if current != previous or current <= 0:
            return False
        previous = current

    return True


def matching_metadata(video_path):
    candidates = [
        video_path.with_suffix(".json"),
        Path(str(video_path) + ".json"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def unique_destination(directory, name):
    candidate = directory / name
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    for index in range(1, 10000):
        candidate = directory / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate

    raise RuntimeError(f"Could not find unique destination for {name}")


def move_pair(video_path, metadata_path, directory):
    directory.mkdir(parents=True, exist_ok=True)
    video_dest = unique_destination(directory, video_path.name)
    metadata_dest = video_dest.with_suffix(".json")

    shutil.move(str(video_path), video_dest)
    if metadata_path and metadata_path.exists():
        shutil.move(str(metadata_path), metadata_dest)

    return video_dest, metadata_dest


def process_video(video_path, timeout):
    command = [str(PYTHON), str(PIPELINE), str(video_path)]
    log(f"Processing {video_path.name}")
    return subprocess.run(command, cwd=BASE_DIR, timeout=timeout, check=False)


def process_once(args):
    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSING_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FAILED_DIR.mkdir(parents=True, exist_ok=True)

    processed_count = 0

    incoming_videos = []
    for extension in VIDEO_EXTENSIONS:
        incoming_videos.extend(INCOMING_DIR.glob(f"*{extension}"))

    for video_path in sorted(set(incoming_videos)):
        if video_path.name.startswith("."):
            continue

        metadata_path = matching_metadata(video_path)
        if metadata_path is None:
            continue

        if not stable_file(video_path, args.stable_checks, args.stable_delay):
            continue
        if not stable_file(metadata_path, args.stable_checks, args.stable_delay):
            continue

        work_video, work_metadata = move_pair(video_path, metadata_path, PROCESSING_DIR)
        try:
            result = process_video(work_video, args.process_timeout)
            if result.returncode == 0:
                move_pair(work_video, work_metadata, PROCESSED_DIR)
                log(f"Processed and archived {work_video.name}")
            else:
                move_pair(work_video, work_metadata, FAILED_DIR)
                log(f"Pipeline failed for {work_video.name} with exit code {result.returncode}")
        except subprocess.TimeoutExpired:
            move_pair(work_video, work_metadata, FAILED_DIR)
            log(f"Pipeline timed out for {work_video.name}")
        except Exception as exc:
            move_pair(work_video, work_metadata, FAILED_DIR)
            log(f"Worker error for {work_video.name}: {exc}")

        processed_count += 1

    return processed_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--stable-checks", type=int, default=2)
    parser.add_argument("--stable-delay", type=float, default=1.0)
    parser.add_argument("--process-timeout", type=int, default=900)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if not PYTHON.exists():
        raise SystemExit(f"Missing Python venv: {PYTHON}")
    if not PIPELINE.exists():
        raise SystemExit(f"Missing pipeline: {PIPELINE}")

    log(f"Watching {INCOMING_DIR}")

    while True:
        process_once(args)
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    sys.exit(main())
