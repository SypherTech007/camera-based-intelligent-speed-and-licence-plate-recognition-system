from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
import os
import sqlite3
import re
import time
import io
import csv
import zipfile
import urllib.request
import urllib.parse
import json
from datetime import datetime, timedelta
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np

try:
    from frsc_lookup import lookup_plate_frsc as remote_frsc_lookup
except ImportError:
    try:
        from .frsc_lookup import lookup_plate_frsc as remote_frsc_lookup
    except ImportError:
        remote_frsc_lookup = None

# Flask app configuration for static file serving on VPS/Gunicorn
app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# =====================================================
# CORS & HEADERS
# =====================================================

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

# =====================================================
# PATHS
# =====================================================

BASE_DIR = os.path.join(os.path.dirname(__file__), "received_events")
DB_PATH = os.path.join(os.path.dirname(__file__), "traffic.db")
APP_DIR = os.path.dirname(__file__)
LOCATION_CACHE_FILE = os.path.join(APP_DIR, "location_cache.json")
PI_STREAM_SOURCE = os.environ.get("PI_STREAM_SOURCE", "http://127.0.0.1:15000/video_feed")
PUBLIC_SERVER_URL = os.environ.get("PUBLIC_SERVER_URL", "http://94.72.102.110:5001")
SCHOOL_SPEED_LIMIT = 30

os.makedirs(BASE_DIR, exist_ok=True)

# =====================================================
# DATABASE
# =====================================================

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS final_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT UNIQUE,
            timestamp TEXT,
            plate TEXT,
            speed TEXT,
            frsc_result TEXT,
            evidence_image TEXT,
            latitude REAL,
            longitude REAL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS plate_correction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT,
            old_plate TEXT,
            new_plate TEXT,
            changed_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)

    cur.execute("""
        INSERT OR IGNORE INTO app_settings (key, value)
        VALUES
            ('speed_limit', ?),
            ('violation_threshold', ?)
    """, (str(SCHOOL_SPEED_LIMIT), str(SCHOOL_SPEED_LIMIT)))

    cur.execute("PRAGMA table_info(final_events)")
    columns = {row["name"] for row in cur.fetchall()}

    def add_column_if_missing(name, definition):
        if name in columns:
            return

        try:
            cur.execute(f"ALTER TABLE final_events ADD COLUMN {name} {definition}")
            columns.add(name)
        except sqlite3.OperationalError as error:
            if "duplicate column name" not in str(error):
                raise

    add_column_if_missing("speed", "TEXT")
    add_column_if_missing("evidence_image", "TEXT")
    add_column_if_missing("latitude", "REAL")
    add_column_if_missing("longitude", "REAL")

    if "gps_lat" in columns:
        cur.execute("""
            UPDATE final_events
            SET latitude = CAST(gps_lat AS REAL)
            WHERE latitude IS NULL
              AND gps_lat IS NOT NULL
              AND TRIM(gps_lat) != ''
        """)

    if "gps_lon" in columns:
        cur.execute("""
            UPDATE final_events
            SET longitude = CAST(gps_lon AS REAL)
            WHERE longitude IS NULL
              AND gps_lon IS NOT NULL
              AND TRIM(gps_lon) != ''
        """)

    conn.commit()
    conn.close()

    backfill_events_from_files()


def load_event_payload(event_id):
    candidates = [
        os.path.join(BASE_DIR, str(event_id), "event.json"),
        os.path.join(BASE_DIR, f"{event_id}.json")
    ]

    for path in candidates:
        if not os.path.exists(path):
            continue

        try:
            with open(path, "r", encoding="utf-8") as event_file:
                return json.load(event_file)
        except (OSError, ValueError):
            return {}

    return {}


def backfill_events_from_files():
    conn = get_db()
    cur = conn.cursor()

    rows = cur.execute("""
        SELECT event_id, speed, latitude, longitude
        FROM final_events
        WHERE speed IS NULL
           OR speed = ''
           OR latitude IS NULL
           OR longitude IS NULL
    """).fetchall()

    for row in rows:
        payload = load_event_payload(row["event_id"])

        if not payload:
            continue

        speed = row["speed"] or payload.get("speed", "")
        latitude = row["latitude"]
        longitude = row["longitude"]

        if latitude is None:
            latitude = parse_coordinate(
                payload.get("latitude") or payload.get("lat") or payload.get("gps_lat")
            )

        if longitude is None:
            longitude = parse_coordinate(
                payload.get("longitude") or payload.get("lng") or payload.get("lon") or payload.get("gps_lon")
            )

        cur.execute("""
            UPDATE final_events
            SET speed = ?, latitude = ?, longitude = ?
            WHERE event_id = ?
        """, (speed, latitude, longitude, row["event_id"]))

    conn.commit()
    conn.close()


def save_event(event_id, timestamp, plate, speed, frsc_result, evidence_image, latitude=None, longitude=None):
    conn = get_db()
    cur = conn.cursor()
    frsc_result = format_frsc_result(frsc_result)

    values = (
        timestamp,
        plate,
        speed,
        frsc_result,
        evidence_image,
        latitude,
        longitude,
        event_id,
    )

    cur.execute("""
        UPDATE final_events
        SET timestamp = ?,
            plate = ?,
            speed = ?,
            frsc_result = ?,
            evidence_image = ?,
            latitude = ?,
            longitude = ?
        WHERE event_id = ?
    """, values)

    if cur.rowcount == 0:
        cur.execute("""
            INSERT INTO final_events
            (
                event_id,
                timestamp,
                plate,
                speed,
                frsc_result,
                evidence_image,
                latitude,
                longitude
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            event_id,
            timestamp,
            plate,
            speed,
            frsc_result,
            evidence_image,
            latitude,
            longitude
        ))

    conn.commit()
    conn.close()


def get_setting_int(key, default):
    conn = get_db()
    cur = conn.cursor()

    row = cur.execute("""
        SELECT value
        FROM app_settings
        WHERE key = ?
    """, (key,)).fetchone()

    conn.close()

    try:
        return int(row["value"]) if row else default
    except (TypeError, ValueError):
        return default


def set_setting(key, value):
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO app_settings (key, value)
        VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
    """, (key, str(value)))

    conn.commit()
    conn.close()


def get_speed_limit():
    return get_setting_int("speed_limit", SCHOOL_SPEED_LIMIT)


def get_violation_threshold():
    return get_setting_int("violation_threshold", get_speed_limit())


def clean_plate(plate):
    return re.sub(r"[^A-Z0-9]", "", str(plate or "").upper())


def update_plate_and_frsc(event_id, new_plate):
    new_plate = clean_plate(new_plate)

    conn = get_db()
    cur = conn.cursor()

    existing = cur.execute("""
        SELECT plate, frsc_result
        FROM final_events
        WHERE event_id = ?
    """, (event_id,)).fetchone()

    if not existing:
        conn.close()
        return None, "Event not found"

    old_plate = existing["plate"] if existing else ""
    new_frsc = lookup_plate_frsc(new_plate)

    if not new_frsc:
        new_frsc = "FRSC Result: No match found"

    cur.execute("""
        UPDATE final_events
        SET plate = ?, frsc_result = ?
        WHERE event_id = ?
    """, (new_plate, new_frsc, event_id))

    if old_plate != new_plate:
        cur.execute("""
            INSERT INTO plate_correction_history
            (event_id, old_plate, new_plate, changed_at)
            VALUES (?, ?, ?, ?)
        """, (
            event_id,
            old_plate,
            new_plate,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

    conn.commit()
    conn.close()

    return new_frsc, None


# =====================================================
# FRSC LOOKUP
# =====================================================

def lookup_plate_frsc(plate):
    plate = clean_plate(plate)

    if not plate:
        return ""

    if not remote_frsc_lookup:
        return ""

    try:
        return format_frsc_result(remote_frsc_lookup(plate))
    except Exception as error:
        return f"FRSC Result: Lookup error - {error}"


def format_frsc_result(frsc_result):
    text = str(frsc_result or "")
    compact = re.sub(r"\s+", " ", text).strip()
    make = ""
    colour = ""

    if not compact:
        return ""

    make_match = re.search(
        r"(?:car\s*|vehicle\s*)?make\s*(?::|\|)\s*(.*?)(?=\s*(?:\||(?:vehicle\s*)?colou?r\s*(?::|\|)|model\s*(?::|\|)|plate\s*(?::|\|)|[\n\r]|$))",
        text,
        re.IGNORECASE
    )
    colour_match = re.search(
        r"(?:vehicle\s*)?colou?r\s*(?::|\|)\s*(.*?)(?=\s*(?:\||plate\s*(?::|\|)|[\n\r]|$))",
        text,
        re.IGNORECASE
    )

    if make_match:
        make = make_match.group(1).strip()

    if colour_match:
        colour = colour_match.group(1).strip()

    if make or colour:
        return f"Car Make: {make or 'Unknown'}\nColour: {colour or 'Unknown'}"

    return compact


def parse_speed_value(speed):
    match = re.search(r"\d+", str(speed or ""))
    return int(match.group()) if match else 0


def parse_coordinate(value):
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def load_location_cache():
    try:
        with open(LOCATION_CACHE_FILE, "r", encoding="utf-8") as cache_file:
            return json.load(cache_file)
    except (OSError, ValueError):
        return {}


def save_location_cache(cache):
    try:
        with open(LOCATION_CACHE_FILE, "w", encoding="utf-8") as cache_file:
            json.dump(cache, cache_file, indent=2, sort_keys=True)
            cache_file.write("\n")
    except OSError:
        pass


def reverse_geocode(latitude, longitude):
    if latitude is None or longitude is None:
        return ""

    cache_key = f"{float(latitude):.5f},{float(longitude):.5f}"
    cache = load_location_cache()
    if cache_key in cache:
        return cache[cache_key]

    query = urllib.parse.urlencode({
        "format": "jsonv2",
        "lat": f"{float(latitude):.7f}",
        "lon": f"{float(longitude):.7f}",
        "zoom": "18",
        "addressdetails": "1",
    })
    request_url = f"https://nominatim.openstreetmap.org/reverse?{query}"
    request_obj = urllib.request.Request(
        request_url,
        headers={"User-Agent": "traffic-evidence-dashboard/1.0"},
    )

    try:
        with urllib.request.urlopen(request_obj, timeout=4) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return ""

    address = payload.get("display_name", "")
    if address:
        cache[cache_key] = address
        save_location_cache(cache)

    return address


def wrap_text(text, max_chars, max_lines):
    words = str(text or "").split()
    lines = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            lines.append(current)
        current = word
        if len(lines) >= max_lines:
            break

    if current and len(lines) < max_lines:
        lines.append(current)

    if len(lines) == max_lines and words:
        lines[-1] = lines[-1][: max_chars - 3].rstrip() + "..."

    return lines


def osm_tile_url(latitude, longitude, zoom=16):
    lat_rad = np.radians(float(latitude))
    n = 2 ** zoom
    x_tile = int((float(longitude) + 180.0) / 360.0 * n)
    y_tile = int((1.0 - np.log(np.tan(lat_rad) + 1 / np.cos(lat_rad)) / np.pi) / 2.0 * n)
    return f"https://tile.openstreetmap.org/{zoom}/{x_tile}/{y_tile}.png"


def fetch_map_tile(latitude, longitude, size):
    if latitude is None or longitude is None:
        return None

    request_obj = urllib.request.Request(
        osm_tile_url(latitude, longitude),
        headers={"User-Agent": "traffic-evidence-dashboard/1.0"},
    )

    try:
        with urllib.request.urlopen(request_obj, timeout=4) as response:
            data = np.frombuffer(response.read(), dtype=np.uint8)
        tile = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if tile is None:
            return None
    except Exception:
        return None

    tile = cv2.resize(tile, size, interpolation=cv2.INTER_AREA)
    center = (size[0] // 2, size[1] // 2)
    cv2.circle(tile, center, 11, (0, 0, 220), -1)
    cv2.circle(tile, center, 15, (255, 255, 255), 2)
    cv2.circle(tile, center, 4, (255, 255, 255), -1)
    return tile


def fallback_map_tile(size):
    width, height = size
    tile = np.zeros((height, width, 3), dtype=np.uint8)
    tile[:] = (42, 48, 52)

    for x in range(0, width, 22):
        cv2.line(tile, (x, 0), (x, height), (65, 72, 76), 1)
    for y in range(0, height, 22):
        cv2.line(tile, (0, y), (width, y), (65, 72, 76), 1)

    center = (width // 2, height // 2)
    cv2.circle(tile, center, 11, (0, 0, 220), -1)
    cv2.circle(tile, center, 15, (255, 255, 255), 2)
    return tile


def stamp_evidence_location(image_path, latitude, longitude, timestamp):
    if latitude is None or longitude is None:
        return

    image = cv2.imread(image_path)
    if image is None:
        return

    height, width = image.shape[:2]
    overlay_width = min(max(430, int(width * 0.48)), width - 24)
    overlay_height = min(150, max(118, height // 3))
    margin = 16
    x0 = max(margin, width - overlay_width - margin)
    y0 = max(margin, height - overlay_height - margin)
    x1 = x0 + overlay_width
    y1 = y0 + overlay_height

    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)
    cv2.rectangle(image, (x0, y0), (x1, y1), (255, 255, 255), 1)

    map_size = (min(132, overlay_width // 3), overlay_height)
    tile = fetch_map_tile(latitude, longitude, map_size)
    if tile is None:
        tile = fallback_map_tile(map_size)
    image[y0:y1, x0:x0 + map_size[0]] = tile

    text_x = x0 + map_size[0] + 12
    text_y = y0 + 27
    text_width = max(20, overlay_width - map_size[0] - 20)
    address = reverse_geocode(latitude, longitude) or "GPS location"
    title_lines = wrap_text(address, max(26, text_width // 11), 2)

    for index, line in enumerate(title_lines):
        cv2.putText(
            image,
            line,
            (text_x, text_y + index * 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    lat_lon = f"Lat {float(latitude):.6f} Long {float(longitude):.6f}"
    time_text = str(timestamp or datetime.utcnow().isoformat() + "Z").replace("T", " ")
    if time_text.endswith("Z"):
        time_text = time_text[:-1] + " UTC"

    base_y = y1 - 42
    cv2.putText(image, lat_lon, (text_x, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(image, time_text, (text_x, base_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.imwrite(image_path, image)


def parse_event_datetime(timestamp):
    value = str(timestamp or "").strip()

    if not value:
        return None

    value = value.replace("Z", "+00:00")

    try:
        return datetime.fromisoformat(value)
    except ValueError:
        pass

    for date_format in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y"
    ):
        try:
            return datetime.strptime(value, date_format)
        except ValueError:
            continue

    return None


def ordinal_day(day):
    if 10 <= day % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")

    return f"{day}{suffix}"


def format_dashboard_day(timestamp):
    parsed = parse_event_datetime(timestamp)

    if not parsed:
        return "Unknown Date"

    return f"{parsed.strftime('%A')}, {ordinal_day(parsed.day)} {parsed.strftime('%B')} {parsed.year}"


def extract_hour(timestamp):
    match = re.search(r"(?:T|\s|^)([01]?\d|2[0-3]):[0-5]\d", str(timestamp or ""))
    return int(match.group(1)) if match else None


def traffic_period(hour):
    if hour is None:
        return "Unknown"
    if 0 <= hour <= 5:
        return "Late Night"
    if 6 <= hour <= 11:
        return "Morning"
    if 12 <= hour <= 16:
        return "Afternoon"
    if 17 <= hour <= 20:
        return "Evening"
    return "Night"


def is_violation_speed(speed):
    return parse_speed_value(speed) > get_violation_threshold()


def severity_for_speed(speed):
    speed_value = parse_speed_value(speed)

    if speed_value > 60:
        return "High"
    if speed_value > 40:
        return "Medium"
    return "Low"


def fetch_all_events():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT *
        FROM final_events
        ORDER BY id DESC
    """)

    rows = [dict(row) for row in cur.fetchall()]
    conn.close()
    return rows


def build_report_data():
    events = fetch_all_events()
    now = datetime.now()
    today = now.date()
    week_start = today - timedelta(days=today.weekday())
    month_start = today.replace(day=1)
    speed_limit = get_speed_limit()
    violation_threshold = get_violation_threshold()

    enriched = []
    plate_counts = {}

    for event in events:
        speed_value = parse_speed_value(event.get("speed"))
        parsed_time = parse_event_datetime(event.get("timestamp"))
        plate = (event.get("plate") or "Unknown").upper().strip() or "Unknown"
        is_violation = speed_value > violation_threshold

        plate_counts[plate] = plate_counts.get(plate, 0) + 1
        enriched.append({
            **event,
            "plate": plate,
            "speed_value": speed_value,
            "parsed_time": parsed_time,
            "is_violation": is_violation,
            "severity": severity_for_speed(speed_value) if is_violation else "Normal",
            "dashboard_day": format_dashboard_day(event.get("timestamp"))
        })

    def inside(start_date, event):
        parsed_time = event["parsed_time"]
        return bool(parsed_time and parsed_time.date() >= start_date)

    today_events = [
        event for event in enriched
        if event["parsed_time"] and event["parsed_time"].date() == today
    ]
    weekly_events = [event for event in enriched if inside(week_start, event)]
    monthly_events = [event for event in enriched if inside(month_start, event)]
    violations = [event for event in enriched if event["is_violation"]]
    leaderboard = sorted(enriched, key=lambda event: event["speed_value"], reverse=True)[:10]
    most_common_plate = max(plate_counts, key=plate_counts.get) if plate_counts else "N/A"

    daily_summary = {
        "vehicles_today": len(today_events),
        "violations": sum(1 for event in today_events if event["is_violation"]),
        "highest_speed": max([event["speed_value"] for event in today_events], default=0),
        "most_common_plate": most_common_plate
    }

    weekly_by_day = {}
    for event in weekly_events:
        label = event["parsed_time"].strftime("%A") if event["parsed_time"] else "Unknown"
        weekly_by_day[label] = weekly_by_day.get(label, 0) + 1

    monthly_by_week = {}
    for event in monthly_events:
        if event["parsed_time"]:
            week_label = "Week " + str(((event["parsed_time"].day - 1) // 7) + 1)
        else:
            week_label = "Unknown"
        monthly_by_week[week_label] = monthly_by_week.get(week_label, 0) + 1

    return {
        "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "speed_limit": speed_limit,
        "violation_threshold": violation_threshold,
        "daily": daily_summary,
        "weekly": {
            "vehicles": len(weekly_events),
            "violations": sum(1 for event in weekly_events if event["is_violation"]),
            "highest_speed": max([event["speed_value"] for event in weekly_events], default=0),
            "chart": weekly_by_day
        },
        "monthly": {
            "vehicles": len(monthly_events),
            "violations": sum(1 for event in monthly_events if event["is_violation"]),
            "highest_speed": max([event["speed_value"] for event in monthly_events], default=0),
            "chart": monthly_by_week
        },
        "events": enriched,
        "violations": sorted(violations, key=lambda event: event["speed_value"], reverse=True),
        "leaderboard": leaderboard
    }


def csv_response(report):
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["ABUAD Traffic Roadwatch Report"])
    writer.writerow(["Generated At", report["generated_at"]])
    writer.writerow(["School Speed Limit", f"{report['speed_limit']} km/h"])
    writer.writerow([])
    writer.writerow(["Daily Report"])
    writer.writerow(["Vehicles Today", report["daily"]["vehicles_today"]])
    writer.writerow(["Violations", report["daily"]["violations"]])
    writer.writerow(["Highest Speed", f"{report['daily']['highest_speed']} km/h"])
    writer.writerow(["Most Common Plate", report["daily"]["most_common_plate"]])
    writer.writerow([])
    writer.writerow(["All Events"])
    writer.writerow(["Event ID", "Plate", "Speed (km/h)", "Timestamp", "Violation", "Severity", "Latitude", "Longitude"])

    for event in report["events"]:
        writer.writerow([
            event.get("event_id", ""),
            event.get("plate", ""),
            f"{event.get('speed_value', '')} km/h",
            event.get("timestamp", ""),
            "Yes" if event["is_violation"] else "No",
            event["severity"],
            event.get("latitude", ""),
            event.get("longitude", "")
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=traffic_report.csv"}
    )


def xlsx_sheet_xml(rows):
    body = []

    for row_index, row in enumerate(rows, start=1):
        cells = []

        for column_index, value in enumerate(row, start=1):
            column_name = ""
            number = column_index

            while number:
                number, remainder = divmod(number - 1, 26)
                column_name = chr(65 + remainder) + column_name

            cell_ref = f"{column_name}{row_index}"
            text = xml_escape(str(value if value is not None else ""))
            cells.append(f'<c r="{cell_ref}" t="inlineStr"><is><t>{text}</t></is></c>')

        body.append(f'<row r="{row_index}">{"".join(cells)}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(body)}</sheetData>'
        '</worksheet>'
    )


def excel_response(report):
    sheets = {
        "Summary": [
            ["Generated At", report["generated_at"]],
            ["School Speed Limit", f"{report['speed_limit']} km/h"],
            ["Vehicles Today", report["daily"]["vehicles_today"]],
            ["Violations Today", report["daily"]["violations"]],
            ["Highest Speed Today", f"{report['daily']['highest_speed']} km/h"],
            ["Most Common Plate", report["daily"]["most_common_plate"]],
            ["Weekly Vehicles", report["weekly"]["vehicles"]],
            ["Monthly Vehicles", report["monthly"]["vehicles"]]
        ],
        "Events": [["Event ID", "Plate", "Speed (km/h)", "Timestamp", "Violation", "Severity", "Latitude", "Longitude"]],
        "Violations": [["Event ID", "Plate", "Speed (km/h)", "Timestamp", "Severity"]],
        "Speed Leaders": [["Rank", "Plate", "Speed (km/h)", "Timestamp"]]
    }

    for event in report["events"]:
        sheets["Events"].append([
            event.get("event_id", ""),
            event.get("plate", ""),
            f"{event.get('speed_value', '')} km/h",
            event.get("timestamp", ""),
            "Yes" if event["is_violation"] else "No",
            event["severity"],
            event.get("latitude", ""),
            event.get("longitude", "")
        ])

    for event in report["violations"]:
        sheets["Violations"].append([
            event.get("event_id", ""),
            event.get("plate", ""),
            f"{event.get('speed_value', '')} km/h",
            event.get("timestamp", ""),
            event["severity"]
        ])

    for index, event in enumerate(report["leaderboard"], start=1):
        sheets["Speed Leaders"].append([
            index,
            event.get("plate", ""),
            f"{event.get('speed_value', '')} km/h",
            event.get("timestamp", "")
        ])

    output = io.BytesIO()

    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as workbook:
        workbook.writestr("[Content_Types].xml", """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/xl/worksheets/sheet3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/xl/worksheets/sheet4.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>""")
        workbook.writestr("_rels/.rels", """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>""")

        sheet_defs = []
        rel_defs = []

        for index, (name, rows) in enumerate(sheets.items(), start=1):
            workbook.writestr(f"xl/worksheets/sheet{index}.xml", xlsx_sheet_xml(rows))
            sheet_defs.append(f'<sheet name="{xml_escape(name)}" sheetId="{index}" r:id="rId{index}"/>')
            rel_defs.append(f'<Relationship Id="rId{index}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{index}.xml"/>')

        workbook.writestr("xl/workbook.xml", f"""<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets>{''.join(sheet_defs)}</sheets>
</workbook>""")
        workbook.writestr("xl/_rels/workbook.xml.rels", f"""<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
{''.join(rel_defs)}
</Relationships>""")

    return Response(
        output.getvalue(),
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=traffic_report.xlsx"}
    )


def pdf_escape(text):
    return str(text).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf_response(report):
    lines = [
        "ABUAD Traffic Roadwatch Report",
        f"Generated At: {report['generated_at']}",
        f"School Speed Limit: {report['speed_limit']} km/h",
        "",
        "Daily Report",
        f"Vehicles today: {report['daily']['vehicles_today']}",
        f"Violations: {report['daily']['violations']}",
        f"Highest speed: {report['daily']['highest_speed']} km/h",
        f"Most common plate: {report['daily']['most_common_plate']}",
        "",
        "Weekly Report",
        f"Vehicles: {report['weekly']['vehicles']}",
        f"Violations: {report['weekly']['violations']}",
        f"Highest speed: {report['weekly']['highest_speed']} km/h",
        "",
        "Monthly Summary",
        f"Vehicles: {report['monthly']['vehicles']}",
        f"Violations: {report['monthly']['violations']}",
        f"Highest speed: {report['monthly']['highest_speed']} km/h",
        "",
        "Top Speed Leaderboard"
    ]

    for index, event in enumerate(report["leaderboard"], start=1):
        lines.append(f"{index}. {event['plate']} - {event['speed_value']} km/h - {event.get('timestamp') or ''}")

    content = ["BT", "/F1 12 Tf", "50 790 Td", "16 TL"]

    for line in lines[:46]:
        content.append(f"({pdf_escape(line)}) Tj")
        content.append("T*")

    content.append("ET")
    stream = "\n".join(content)
    objects = [
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj",
        "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj",
        "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj",
        "4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj",
        f"5 0 obj << /Length {len(stream.encode('utf-8'))} >> stream\n{stream}\nendstream endobj"
    ]

    pdf = ["%PDF-1.4"]
    offsets = [0]

    for obj in objects:
        offsets.append(sum(len(part.encode("utf-8")) + 1 for part in pdf))
        pdf.append(obj)

    xref_offset = sum(len(part.encode("utf-8")) + 1 for part in pdf)
    pdf.append(f"xref\n0 {len(objects) + 1}")
    pdf.append("0000000000 65535 f ")

    for offset in offsets[1:]:
        pdf.append(f"{offset:010d} 00000 n ")

    pdf.append(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>")
    pdf.append("startxref")
    pdf.append(str(xref_offset))
    pdf.append("%%EOF")

    return Response(
        "\n".join(pdf).encode("utf-8"),
        mimetype="application/pdf",
        headers={"Content-Disposition": "attachment; filename=traffic_report.pdf"}
    )


def get_stream_source():
    source = os.environ.get("PI_STREAM_SOURCE", PI_STREAM_SOURCE)
    return int(source) if str(source).isdigit() else source


def is_stream_url(source):
    return isinstance(source, str) and source.startswith(("http://", "https://"))


def generate_remote_frames(source):
    while True:
        try:
            with urllib.request.urlopen(source, timeout=15) as stream:
                while True:
                    chunk = stream.read(8192)

                    if not chunk:
                        break

                    yield chunk
        except Exception:
            time.sleep(1)


def generate_pi_frames():
    try:
        import cv2
    except ImportError:
        while True:
            time.sleep(1)
            yield b""

    cap = cv2.VideoCapture(get_stream_source())

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                time.sleep(0.25)
                continue

            ok, buffer = cv2.imencode(".jpg", frame)

            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                buffer.tobytes() +
                b"\r\n"
            )
    finally:
        cap.release()


# =====================================================
# API ROUTES
# =====================================================

@app.route("/events")
def get_events():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT *
        FROM final_events
        ORDER BY id DESC
        LIMIT 300
    """)

    rows = cur.fetchall()
    conn.close()

    events = []

    for row in rows:
        event = dict(row)
        event["frsc_result"] = format_frsc_result(event.get("frsc_result", ""))
        events.append(event)

    return jsonify(events)


@app.route("/video_feed")
def video_feed():
    source = get_stream_source()

    if is_stream_url(source):
        return Response(
            generate_remote_frames(source),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    return Response(
        generate_pi_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/live_feed/status")
def live_feed_status():
    source = get_stream_source()

    return jsonify({
        "source": str(source),
        "server_url": PUBLIC_SERVER_URL,
        "mode": "vps_proxy" if is_stream_url(source) else "local_opencv",
        "status": "ready"
    })


@app.route("/map_points")
def map_points():
    violation_threshold = get_violation_threshold()
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT event_id, plate, speed, timestamp, latitude, longitude
        FROM final_events
        WHERE latitude IS NOT NULL
          AND longitude IS NOT NULL
        ORDER BY id DESC
        LIMIT 500
    """)

    rows = cur.fetchall()
    conn.close()

    points = []

    for row in rows:
        speed_value = parse_speed_value(row["speed"])
        is_violation = speed_value > violation_threshold
        severity = severity_for_speed(speed_value) if is_violation else "Normal"
        intensity = 0.35

        if severity == "Low":
            intensity = 0.55
        elif severity == "Medium":
            intensity = 0.75
        elif severity == "High":
            intensity = 1

        points.append({
            "event_id": row["event_id"],
            "plate": row["plate"] or "Unknown",
            "speed": row["speed"],
            "speed_value": speed_value,
            "timestamp": row["timestamp"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "is_violation": is_violation,
            "severity": severity,
            "intensity": intensity
        })

    return jsonify({
        "speed_limit": get_speed_limit(),
        "violation_threshold": violation_threshold,
        "points": points
    })


@app.route("/analytics/core")
def analytics_core():
    violation_threshold = get_violation_threshold()
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT speed
        FROM final_events
    """)

    speeds = [parse_speed_value(row["speed"]) for row in cur.fetchall()]
    total = len(speeds)
    avg_speed = (sum(speeds) / total) if total else 0
    max_speed = max(speeds) if speeds else 0
    violations = sum(1 for speed in speeds if speed > violation_threshold)

    conn.close()

    return jsonify({
        "total": total,
        "avg": round(avg_speed, 1),
        "max": max_speed,
        "violations": violations
    })


@app.route("/analytics/details")
def analytics_details():
    violation_threshold = get_violation_threshold()
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT plate, speed, timestamp
        FROM final_events
        ORDER BY id ASC
    """)

    rows = cur.fetchall()
    conn.close()

    speed_bins = {
        "0-20": 0,
        "20-40": 0,
        "40-60": 0,
        "60-80": 0,
        "80+": 0
    }
    hourly_volume = {str(hour).zfill(2) + ":00": 0 for hour in range(24)}
    periods = {
        "Late Night": 0,
        "Morning": 0,
        "Afternoon": 0,
        "Evening": 0,
        "Night": 0,
        "Unknown": 0
    }
    plate_counts = {}

    violations = 0
    non_violations = 0
    first_detection = ""
    latest_detection = ""

    for row in rows:
        speed = parse_speed_value(row["speed"])
        hour = extract_hour(row["timestamp"])
        plate = (row["plate"] or "Unknown").upper().strip() or "Unknown"

        if speed > violation_threshold:
            violations += 1
        else:
            non_violations += 1

        if speed < 20:
            speed_bins["0-20"] += 1
        elif speed < 40:
            speed_bins["20-40"] += 1
        elif speed < 60:
            speed_bins["40-60"] += 1
        elif speed < 80:
            speed_bins["60-80"] += 1
        else:
            speed_bins["80+"] += 1

        if hour is not None:
            hourly_volume[str(hour).zfill(2) + ":00"] += 1

        periods[traffic_period(hour)] += 1
        plate_counts[plate] = plate_counts.get(plate, 0) + 1

        if row["timestamp"]:
            if not first_detection:
                first_detection = row["timestamp"]
            latest_detection = row["timestamp"]

    busiest_hour_label = max(hourly_volume, key=hourly_volume.get) if rows else "N/A"
    busiest_hour_count = hourly_volume.get(busiest_hour_label, 0)
    busiest_period_label = max(periods, key=periods.get) if rows else "N/A"

    top_plates = sorted(
        plate_counts.items(),
        key=lambda item: item[1],
        reverse=True
    )[:5]

    return jsonify({
        "detections": len(rows),
        "unique_plates": len(plate_counts),
        "first_detection": first_detection,
        "latest_detection": latest_detection,
        "violations": violations,
        "non_violations": non_violations,
        "speed_distribution": speed_bins,
        "hourly_volume": hourly_volume,
        "active_periods": periods,
        "rush_hour_prediction": {
            "hour": busiest_hour_label,
            "count": busiest_hour_count,
            "period": busiest_period_label
        },
        "top_plates": [
            {"plate": plate, "count": count}
            for plate, count in top_plates
        ]
    })


@app.route("/violations/details")
def violations_details():
    speed_limit = get_speed_limit()
    violation_threshold = get_violation_threshold()
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT event_id, plate, speed, timestamp, evidence_image
        FROM final_events
    """)

    rows = cur.fetchall()
    conn.close()

    violations = []
    plate_counts = {}

    for row in rows:
        speed_value = parse_speed_value(row["speed"])

        if speed_value <= violation_threshold:
            continue

        plate = (row["plate"] or "Unknown").upper().strip() or "Unknown"
        image_url = ""

        if row["evidence_image"]:
            image_url = f"/files/{row['event_id']}/{row['evidence_image']}"

        plate_counts[plate] = plate_counts.get(plate, 0) + 1
        violations.append({
            "event_id": row["event_id"],
            "plate": plate,
            "speed": row["speed"],
            "speed_value": speed_value,
            "timestamp": row["timestamp"],
            "evidence_image": row["evidence_image"],
            "image_url": image_url,
            "severity": severity_for_speed(speed_value)
        })

    violations.sort(key=lambda item: item["speed_value"], reverse=True)
    violator_counts = dict(sorted(
        plate_counts.items(),
        key=lambda item: item[1],
        reverse=True
    ))

    return jsonify({
        "speed_limit": speed_limit,
        "violation_threshold": violation_threshold,
        "total": len(violations),
        "violations": violations,
        "violator_counts": violator_counts
    })


@app.route("/speed_leaderboard")
def speed_leaderboard():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT event_id, plate, speed, timestamp, evidence_image
        FROM final_events
    """)

    rows = cur.fetchall()
    conn.close()

    leaderboard = []

    for row in rows:
        speed_value = parse_speed_value(row["speed"])

        if speed_value <= 0:
            continue

        image_url = ""

        if row["evidence_image"]:
            image_url = f"/files/{row['event_id']}/{row['evidence_image']}"

        leaderboard.append({
            "event_id": row["event_id"],
            "plate": (row["plate"] or "Unknown").upper().strip() or "Unknown",
            "speed": row["speed"],
            "speed_value": speed_value,
            "timestamp": row["timestamp"],
            "image_url": image_url
        })

    leaderboard.sort(key=lambda item: item["speed_value"], reverse=True)

    return jsonify({
        "leaders": leaderboard[:10]
    })


@app.route("/reports/data")
def reports_data():
    report = build_report_data()

    return jsonify({
        "generated_at": report["generated_at"],
        "speed_limit": report["speed_limit"],
        "violation_threshold": report["violation_threshold"],
        "daily": report["daily"],
        "weekly": report["weekly"],
        "monthly": report["monthly"]
    })


@app.route("/reports/export/<file_type>")
def export_report(file_type):
    report = build_report_data()

    if file_type == "csv":
        return csv_response(report)

    if file_type == "excel":
        return excel_response(report)

    if file_type == "pdf":
        return pdf_response(report)

    return jsonify({
        "status": "error",
        "message": "Unsupported report format"
    }), 400


@app.route("/plate_corrections")
def plate_corrections():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT *
        FROM plate_correction_history
        ORDER BY id DESC
        LIMIT 300
    """)

    rows = cur.fetchall()
    conn.close()

    return jsonify([dict(row) for row in rows])


@app.route("/system_settings", methods=["GET", "POST"])
def system_settings():
    if request.method == "POST":
        data = request.get_json() or {}

        try:
            speed_limit = int(data.get("speed_limit", get_speed_limit()))
            violation_threshold = int(data.get("violation_threshold", speed_limit))
        except (TypeError, ValueError):
            return jsonify({
                "status": "error",
                "message": "Thresholds must be numbers"
            }), 400

        if speed_limit < 1 or violation_threshold < 1:
            return jsonify({
                "status": "error",
                "message": "Thresholds must be greater than zero"
            }), 400

        set_setting("speed_limit", speed_limit)
        set_setting("violation_threshold", violation_threshold)

    return jsonify({
        "status": "updated" if request.method == "POST" else "ok",
        "speed_limit": get_speed_limit(),
        "violation_threshold": get_violation_threshold()
    })


@app.route("/update_plate", methods=["POST"])
def update_plate():
    data = request.get_json(silent=True) or {}

    event_id = data.get("event_id", "")
    new_plate = clean_plate(data.get("plate", ""))

    if not event_id or not new_plate:
        return jsonify({
            "status": "error",
            "message": "Missing event_id or plate"
        }), 400

    new_frsc, error = update_plate_and_frsc(event_id, new_plate)

    if error:
        return jsonify({
            "status": "error",
            "message": error
        }), 404

    return jsonify({
        "status": "updated",
        "plate": new_plate,
        "frsc_result": new_frsc
    })


@app.route("/final_event", methods=["POST"])
def receive_final_event():
    event_id = request.form.get("event_id", "")
    timestamp = request.form.get("timestamp", "")
    plate = request.form.get("plate", "")
    speed = request.form.get("speed", "")
    frsc_result = request.form.get("frsc_result", "")
    latitude = parse_coordinate(
        request.form.get("latitude") or request.form.get("lat") or request.form.get("gps_lat")
    )
    longitude = parse_coordinate(
        request.form.get("longitude") or request.form.get("lng") or request.form.get("gps_lon")
    )

    if not event_id or not plate:
        return jsonify({
            "status": "error",
            "message": "Missing event_id or plate"
        }), 400

    event_folder = os.path.join(BASE_DIR, event_id)
    os.makedirs(event_folder, exist_ok=True)

    evidence_filename = ""

    if "evidence" in request.files:
        evidence = request.files["evidence"]
        evidence_filename = "evidence.jpg"

        evidence_path = os.path.join(event_folder, evidence_filename)
        evidence.save(evidence_path)
        stamp_evidence_location(evidence_path, latitude, longitude, timestamp)

    event_payload = {
        "event_id": event_id,
        "timestamp": timestamp,
        "plate": plate,
        "speed": speed,
        "frsc_result": frsc_result,
        "evidence_image": evidence_filename,
        "latitude": latitude,
        "longitude": longitude,
    }

    try:
        with open(os.path.join(event_folder, "event.json"), "w", encoding="utf-8") as event_file:
            json.dump(event_payload, event_file, indent=2)
            event_file.write("\n")
    except OSError:
        pass

    save_event(
        event_id=event_id,
        timestamp=timestamp,
        plate=plate,
        speed=speed,
        frsc_result=frsc_result,
        evidence_image=evidence_filename,
        latitude=latitude,
        longitude=longitude
    )

    return jsonify({
        "status": "stored",
        "event_id": event_id
    })


@app.route("/files/<event_id>/<filename>")
def serve_file(event_id, filename):
    try:
        folder = os.path.join(BASE_DIR, event_id)
        return send_from_directory(folder, filename)
    except Exception:
        return jsonify({"error": f"File {filename} not found"}), 404


@app.route("/logo")
def serve_logo():
    try:
        return send_from_directory(APP_DIR, "logo.png")
    except Exception:
        return jsonify({"error": "Logo not found"}), 404


@app.route("/static/<path:filename>")
def serve_static(filename):
    try:
        return send_from_directory(APP_DIR, filename)
    except Exception:
        return jsonify({"error": f"File {filename} not found"}), 404


# =====================================================
# DASHBOARD UI
# =====================================================

@app.route("/")
def dashboard():
    return """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>ABUAD Traffic Roadwatch Dashboard</title>
<link
    rel="stylesheet"
    href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
>

<style>
*{
    box-sizing:border-box;
}

:root{
    --bg:#020617;
    --panel:rgba(15,23,42,0.82);
    --panel-strong:rgba(15,23,42,0.94);
    --panel-soft:rgba(30,41,59,0.72);
    --border:rgba(148,163,184,0.18);
    --border-strong:rgba(56,189,248,0.26);
    --text:#f8fafc;
    --muted:#94a3b8;
    --blue:#38bdf8;
    --blue-deep:#2563eb;
    --green:#22c55e;
    --yellow:#facc15;
    --red:#ef4444;
    --shadow:0 22px 70px rgba(0,0,0,0.38);
}

body{
    margin:0;
    min-height:100vh;
    font-family:Inter,Segoe UI,Arial,sans-serif;
    background:
        radial-gradient(circle at top left,rgba(56,189,248,0.18),transparent 34%),
        radial-gradient(circle at 82% 8%,rgba(37,99,235,0.16),transparent 30%),
        linear-gradient(145deg,#020617 0%,#07111f 42%,#0f172a 100%);
    color:var(--text);
    overflow-x:hidden;
}

body::before{
    content:"";
    position:fixed;
    inset:0;
    background:url('/logo') center center no-repeat;
    background-size:420px;
    opacity:0.035;
    z-index:0;
    pointer-events:none;
    filter:drop-shadow(0 0 50px rgba(56,189,248,0.2));
}

body::after{
    content:"";
    position:fixed;
    inset:0;
    background-image:
        linear-gradient(rgba(148,163,184,0.045) 1px,transparent 1px),
        linear-gradient(90deg,rgba(148,163,184,0.045) 1px,transparent 1px);
    background-size:48px 48px;
    mask-image:linear-gradient(to bottom,rgba(0,0,0,0.75),transparent 82%);
    pointer-events:none;
    z-index:0;
}

/* SIDEBAR */

.sidebar{
    position:fixed;
    top:0;
    left:0;
    width:260px;
    height:100vh;
    background:linear-gradient(180deg,rgba(2,6,23,0.98),rgba(15,23,42,0.94));
    border-right:1px solid var(--border);
    box-shadow:18px 0 55px rgba(0,0,0,0.28);
    padding:24px 18px;
    z-index:100;
    transition:0.35s ease;
    overflow-y:auto;
    backdrop-filter:blur(18px);
}

.sidebar.hidden{
    left:-300px;
}

.sidebar img{
    width:76px;
    display:block;
    margin:0 auto 18px auto;
    filter:drop-shadow(0 0 20px rgba(56,189,248,0.24));
}

.sidebar h2{
    text-align:center;
    font-size:18px;
    line-height:1.3;
    margin:0 0 26px 0;
    color:#e0f2fe;
}

.menu-btn{
    width:100%;
    border:none;
    background:rgba(30,41,59,0.62);
    color:#dbeafe;
    padding:13px 14px;
    margin-bottom:9px;
    border-radius:8px;
    border:1px solid transparent;
    cursor:pointer;
    text-align:left;
    font-weight:700;
    transition:0.2s ease;
}

.menu-btn:hover{
    background:linear-gradient(90deg,rgba(37,99,235,0.9),rgba(56,189,248,0.76));
    border-color:rgba(186,230,253,0.35);
    color:white;
    transform:translateX(4px);
}

.menu-btn.active{
    background:linear-gradient(90deg,#1d4ed8,#0ea5e9);
    border-color:rgba(186,230,253,0.42);
    color:white;
    box-shadow:0 12px 32px rgba(14,165,233,0.2);
}

.toggle-btn{
    position:fixed;
    top:20px;
    left:20px;
    z-index:200;
    border:none;
    background:linear-gradient(135deg,#1e40af,#0284c7);
    color:white;
    padding:12px 16px;
    border-radius:8px;
    cursor:pointer;
    box-shadow:0 14px 34px rgba(2,132,199,0.28);
}

.main{
    margin-left:280px;
    min-height:100vh;
    padding:26px 28px 40px;
    transition:0.35s ease;
    position:relative;
    z-index:2;
}

.main.full{
    margin-left:0;
}

/* TOP BAR */

.top-bar{
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:18px;
    margin-bottom:24px;
    padding:18px 20px;
    background:linear-gradient(135deg,rgba(15,23,42,0.86),rgba(30,41,59,0.62));
    border:1px solid var(--border);
    border-radius:8px;
    box-shadow:var(--shadow);
    backdrop-filter:blur(14px);
    position:relative;
    z-index:20;
}

.top-bar h1{
    margin:0;
    font-size:28px;
    letter-spacing:0;
    color:#e0f2fe;
    flex:0 0 auto;
}

.search-box{
    width:min(360px,42vw);
    max-width:100%;
    padding:12px 14px;
    border:1px solid var(--border);
    border-radius:8px;
    background:rgba(2,6,23,0.62);
    color:var(--text);
    outline:none;
    box-shadow:inset 0 1px 0 rgba(255,255,255,0.04);
}

.search-box:focus{
    border-color:var(--blue);
    box-shadow:0 0 0 3px rgba(56,189,248,0.14);
}

.dashboard-actions{
    display:flex;
    align-items:center;
    gap:10px;
    flex-wrap:nowrap;
    justify-content:flex-end;
    flex:1;
    min-width:360px;
}

.filter-wrap{
    position:relative;
    flex:0 0 auto;
}

.filter-btn{
    min-width:112px;
    border:1px solid rgba(186,230,253,0.34);
    background:linear-gradient(135deg,#0ea5e9,#1d4ed8);
    color:white;
    padding:12px 16px;
    border-radius:8px;
    cursor:pointer;
    font-weight:700;
    box-shadow:0 14px 34px rgba(2,132,199,0.22);
    display:inline-flex;
    align-items:center;
    justify-content:center;
    gap:8px;
    transition:0.18s ease;
}

.filter-btn::before{
    content:"";
    width:14px;
    height:14px;
    display:inline-block;
    background:
        linear-gradient(#fff,#fff) 0 2px / 14px 2px no-repeat,
        linear-gradient(#fff,#fff) 3px 6px / 8px 2px no-repeat,
        linear-gradient(#fff,#fff) 5px 10px / 4px 2px no-repeat;
    opacity:0.95;
}

.filter-btn:hover{
    transform:translateY(-1px);
    border-color:rgba(224,242,254,0.72);
    box-shadow:0 18px 40px rgba(14,165,233,0.3);
}

.filter-menu{
    position:absolute;
    right:0;
    top:calc(100% + 10px);
    width:260px;
    display:none;
    padding:14px;
    background:var(--panel-strong);
    border:1px solid var(--border-strong);
    border-radius:8px;
    box-shadow:var(--shadow);
    z-index:80;
}

.filter-menu.open{
    display:block;
}

.filter-label{
    display:block;
    color:#bae6fd;
    font-size:12px;
    font-weight:700;
    margin-bottom:8px;
    text-transform:uppercase;
}

.filter-select{
    width:100%;
    margin-bottom:12px;
    padding:10px 12px;
    border-radius:8px;
    border:1px solid var(--border);
    background:#020617;
    color:var(--text);
}

.filter-check{
    display:flex;
    gap:9px;
    align-items:center;
    color:#cbd5e1;
    font-size:14px;
}

/* CARDS */

.cards{
    display:flex;
    gap:16px;
    flex-wrap:wrap;
    margin-bottom:22px;
}

.card{
    flex:1;
    min-width:180px;
    background:linear-gradient(145deg,rgba(30,41,59,0.86),rgba(15,23,42,0.8));
    padding:20px;
    border-radius:8px;
    border:1px solid var(--border);
    box-shadow:0 16px 44px rgba(0,0,0,0.22);
    text-align:center;
    position:relative;
    overflow:hidden;
}

.card::before{
    content:"";
    position:absolute;
    left:0;
    top:0;
    width:100%;
    height:3px;
    background:linear-gradient(90deg,var(--blue),var(--green));
}

.card-title{
    font-size:14px;
    margin-bottom:10px;
    color:var(--muted);
    font-weight:700;
}

.card-value{
    font-size:28px;
    font-weight:bold;
    color:#f8fafc;
}

.view{
    display:none;
}

.view.active{
    display:block;
    min-height:calc(100vh - 52px);
    padding:0;
}

.view.active > .top-bar,
.view.active > .cards,
.view.active > .dashboard-grid,
.view.active > .analytics-grid,
.view.active > .live-layout,
.view.active > .table-wrap,
.view.active > .violator-chart,
.view.active > .export-actions,
.view.active > .report-grid{
    animation:sectionFade 0.22s ease both;
}

@keyframes sectionFade{
    from{
        opacity:0;
        transform:translateY(6px);
    }
    to{
        opacity:1;
        transform:translateY(0);
    }
}

.dashboard-grid{
    display:grid;
    grid-template-columns:minmax(520px,1fr) 320px;
    gap:18px;
    align-items:start;
    position:relative;
    z-index:1;
}

.map-panel{
    background:var(--panel);
    border:1px solid var(--border);
    border-radius:8px;
    padding:18px;
    box-shadow:var(--shadow);
}

.small-map{
    width:100%;
    height:280px;
    border-radius:8px;
    overflow:hidden;
    background:#020617;
    border:1px solid var(--border);
}

.heat-map{
    width:100%;
    height:260px;
    border-radius:8px;
    overflow:hidden;
    background:#020617;
    cursor:pointer;
    border:1px solid var(--border);
}

.small-map{
    cursor:pointer;
}

.map-meta{
    display:flex;
    justify-content:space-between;
    gap:12px;
    margin-top:12px;
    color:var(--muted);
    font-size:13px;
}

.map-modal{
    position:fixed;
    inset:0;
    display:none;
    align-items:center;
    justify-content:center;
    padding:34px;
    background:rgba(2,6,23,0.9);
    z-index:520;
    backdrop-filter:blur(9px);
}

.map-modal.open{
    display:flex;
}

.modal-map{
    width:min(1120px,92vw);
    height:min(720px,82vh);
    border-radius:8px;
    overflow:hidden;
    border:1px solid var(--border-strong);
    box-shadow:0 28px 90px rgba(0,0,0,0.68);
}

.analytics-grid{
    display:grid;
    grid-template-columns:repeat(2,minmax(280px,1fr));
    gap:18px;
}

.chart-card{
    background:var(--panel);
    border:1px solid var(--border);
    border-radius:8px;
    padding:20px;
    min-height:260px;
    box-shadow:var(--shadow);
}

.chart-card.wide{
    grid-column:1 / -1;
}

.chart-title{
    font-size:16px;
    font-weight:bold;
    margin-bottom:16px;
    color:#e0f2fe;
}

.pie-row{
    display:flex;
    align-items:center;
    gap:24px;
    min-height:185px;
}

.pie-chart{
    width:180px;
    height:180px;
    border-radius:50%;
    background:conic-gradient(#ef4444 0deg, #22c55e 0deg);
    box-shadow:inset 0 0 0 18px rgba(2,6,23,0.58),0 20px 45px rgba(0,0,0,0.24);
    flex:0 0 auto;
}

.legend-item{
    display:flex;
    align-items:center;
    gap:10px;
    margin-bottom:12px;
    color:#cbd5e1;
}

.legend-swatch{
    width:12px;
    height:12px;
    border-radius:3px;
}

.bar-row{
    display:grid;
    grid-template-columns:88px 1fr 42px;
    align-items:center;
    gap:12px;
    margin-bottom:12px;
    color:#cbd5e1;
    font-size:13px;
}

.bar-track{
    height:14px;
    background:rgba(2,6,23,0.72);
    border:1px solid rgba(148,163,184,0.08);
    border-radius:999px;
    overflow:hidden;
}

.bar-fill{
    height:100%;
    min-width:3px;
    border-radius:999px;
    background:linear-gradient(90deg,var(--blue-deep),var(--blue),var(--green));
    box-shadow:0 0 18px rgba(56,189,248,0.26);
}

.hour-grid{
    display:grid;
    grid-template-columns:repeat(24,1fr);
    align-items:end;
    gap:7px;
    min-height:180px;
    padding-top:10px;
}

.hour-bar{
    display:flex;
    flex-direction:column;
    align-items:center;
    justify-content:end;
    gap:8px;
    min-width:0;
    color:var(--muted);
    font-size:11px;
}

.hour-fill{
    width:100%;
    min-height:3px;
    border-radius:6px 6px 0 0;
    background:linear-gradient(180deg,#7dd3fc,#0284c7);
    box-shadow:0 0 16px rgba(56,189,248,0.24);
}

.prediction-box{
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:18px;
    padding:18px;
    border-radius:8px;
    background:rgba(2,6,23,0.46);
    border:1px solid var(--border);
}

.prediction-main{
    font-size:32px;
    font-weight:bold;
    color:var(--blue);
}

.muted{
    color:var(--muted);
}

.plate-list{
    display:grid;
    gap:10px;
}

.plate-stat{
    display:flex;
    justify-content:space-between;
    padding:10px 12px;
    border-radius:8px;
    background:rgba(2,6,23,0.46);
    border:1px solid rgba(148,163,184,0.1);
}

.live-layout{
    display:grid;
    grid-template-columns:minmax(360px,1fr) 340px;
    gap:18px;
    align-items:start;
}

.feed-panel,
.event-panel{
    background:var(--panel);
    border:1px solid var(--border);
    border-radius:8px;
    padding:18px;
    box-shadow:var(--shadow);
}

.feed-frame{
    width:100%;
    aspect-ratio:16 / 9;
    background:#020617;
    border-radius:8px;
    overflow:hidden;
    display:flex;
    align-items:center;
    justify-content:center;
    border:1px solid var(--border);
    cursor:pointer;
    position:relative;
}

.feed-frame::after{
    content:"Click to enlarge";
    position:absolute;
    right:12px;
    bottom:12px;
    padding:7px 10px;
    border-radius:8px;
    background:rgba(2,6,23,0.72);
    border:1px solid rgba(186,230,253,0.2);
    color:#e0f2fe;
    font-size:12px;
    font-weight:700;
    opacity:0;
    transition:0.18s ease;
}

.feed-frame:hover::after{
    opacity:1;
}

.feed-frame img{
    width:100%;
    height:100%;
    object-fit:cover;
}

.live-modal{
    position:fixed;
    inset:0;
    display:none;
    align-items:center;
    justify-content:center;
    padding:34px;
    background:rgba(2,6,23,0.9);
    z-index:525;
    backdrop-filter:blur(9px);
}

.live-modal.open{
    display:flex;
}

.live-modal img{
    width:min(1180px,92vw);
    max-height:84vh;
    aspect-ratio:16 / 9;
    object-fit:contain;
    border-radius:8px;
    border:1px solid var(--border-strong);
    background:#020617;
    box-shadow:0 30px 90px rgba(0,0,0,0.68);
}

.feed-meta{
    display:flex;
    justify-content:space-between;
    align-items:center;
    gap:12px;
    margin-top:14px;
    color:#cbd5e1;
    font-size:13px;
}

.live-dot{
    width:10px;
    height:10px;
    border-radius:50%;
    background:#22c55e;
    box-shadow:0 0 18px rgba(34,197,94,0.95);
    display:inline-block;
    margin-right:8px;
}

.event-list{
    display:grid;
    gap:10px;
}

.event-item{
    padding:12px;
    border-radius:8px;
    background:rgba(2,6,23,0.46);
    border:1px solid rgba(148,163,184,0.1);
}

.event-main{
    display:flex;
    justify-content:space-between;
    gap:12px;
    font-weight:bold;
}

.event-time{
    color:var(--muted);
    font-size:13px;
    margin-top:6px;
}

.severity-badge{
    display:inline-flex;
    align-items:center;
    justify-content:center;
    min-width:76px;
    padding:6px 10px;
    border-radius:999px;
    font-size:12px;
    font-weight:bold;
}

.severity-low{
    background:rgba(250,204,21,0.16);
    color:#fde047;
}

.severity-medium{
    background:rgba(249,115,22,0.18);
    color:#fb923c;
}

.severity-high{
    background:rgba(239,68,68,0.18);
    color:#f87171;
}

.limit-note{
    color:#cbd5e1;
    margin-bottom:16px;
    padding:12px 14px;
    background:rgba(14,165,233,0.1);
    border:1px solid rgba(56,189,248,0.16);
    border-radius:8px;
}

.violator-chart{
    margin-top:22px;
    background:var(--panel);
    border:1px solid var(--border);
    border-radius:8px;
    padding:20px;
    box-shadow:var(--shadow);
}

.rank-badge{
    display:inline-flex;
    align-items:center;
    justify-content:center;
    width:34px;
    height:34px;
    border-radius:50%;
    background:rgba(2,6,23,0.72);
    color:#cbd5e1;
    font-weight:bold;
    border:1px solid rgba(148,163,184,0.12);
}

.trophy-rank{
    width:42px;
    height:42px;
    border-radius:12px;
    position:relative;
    color:#111827;
    font-size:0;
    box-shadow:0 14px 30px rgba(0,0,0,0.26);
}

.trophy-rank::before{
    content:"";
    position:absolute;
    top:8px;
    left:11px;
    width:20px;
    height:15px;
    border-radius:4px 4px 8px 8px;
    background:currentColor;
}

.trophy-rank::after{
    content:"";
    position:absolute;
    left:14px;
    bottom:8px;
    width:14px;
    height:4px;
    border-radius:999px;
    background:currentColor;
    box-shadow:0 -5px 0 -1px currentColor;
}

.trophy-rank .trophy-handles{
    position:absolute;
    inset:10px 6px auto;
    height:12px;
    border-left:4px solid currentColor;
    border-right:4px solid currentColor;
    border-radius:8px;
}

.trophy-rank .rank-number{
    position:absolute;
    inset:5px 0 auto;
    text-align:center;
    font-size:10px;
    font-weight:900;
    color:#020617;
    z-index:2;
}

.rank-gold{
    background:linear-gradient(135deg,#fef08a,#facc15 45%,#ca8a04);
    color:#facc15;
    border-color:rgba(250,204,21,0.58);
}

.rank-silver{
    background:linear-gradient(135deg,#f8fafc,#cbd5e1 48%,#64748b);
    color:#cbd5e1;
    border-color:rgba(226,232,240,0.56);
}

.rank-bronze{
    background:linear-gradient(135deg,#fed7aa,#fb923c 45%,#92400e);
    color:#fb923c;
    border-color:rgba(251,146,60,0.56);
}

.leaderboard-speed{
    font-size:22px;
    font-weight:bold;
    color:#facc15;
}

.export-actions{
    display:flex;
    gap:12px;
    flex-wrap:wrap;
    margin-bottom:22px;
}

.export-btn{
    border:none;
    background:linear-gradient(135deg,#2563eb,#0284c7);
    color:white;
    padding:12px 16px;
    border-radius:8px;
    cursor:pointer;
    text-decoration:none;
    display:inline-flex;
    align-items:center;
    justify-content:center;
    font-weight:700;
    box-shadow:0 14px 34px rgba(37,99,235,0.22);
    transition:0.2s ease;
}

.export-btn:hover{
    background:linear-gradient(135deg,#1d4ed8,#0369a1);
    transform:translateY(-1px);
}

.report-grid{
    display:grid;
    grid-template-columns:repeat(3,minmax(220px,1fr));
    gap:18px;
}

.report-card{
    background:var(--panel);
    border:1px solid var(--border);
    border-radius:8px;
    padding:20px;
    box-shadow:var(--shadow);
}

.report-list{
    display:grid;
    gap:12px;
}

.report-line{
    display:flex;
    justify-content:space-between;
    gap:14px;
    padding-bottom:10px;
    border-bottom:1px solid rgba(255,255,255,0.08);
    color:#cbd5e1;
}

.settings-form{
    max-width:560px;
    display:grid;
    gap:16px;
}

.settings-field{
    display:grid;
    gap:8px;
}

.settings-field label{
    color:#bae6fd;
    font-weight:700;
}

.settings-input{
    width:100%;
    padding:12px 14px;
    border-radius:8px;
    border:1px solid var(--border);
    background:rgba(2,6,23,0.62);
    color:var(--text);
    outline:none;
}

.settings-input:focus{
    border-color:var(--blue);
    box-shadow:0 0 0 3px rgba(56,189,248,0.14);
}

.settings-note{
    color:var(--muted);
    line-height:1.5;
}

.settings-status{
    color:var(--green);
    font-weight:700;
}

.date-divider{
    background:rgba(56,189,248,0.12);
    color:#bae6fd;
    font-weight:bold;
}

.date-divider td{
    padding:12px 14px;
}

@media(max-width:900px){
    .sidebar{
        width:230px;
    }

    .main{
        margin-left:0;
        padding:86px 16px 26px;
    }

    .top-bar{
        align-items:flex-start;
        flex-direction:column;
    }

    .search-box{
        width:100%;
    }

    .dashboard-actions{
        width:100%;
        justify-content:stretch;
        flex-wrap:wrap;
        min-width:0;
    }

    .dashboard-actions .search-box{
        width:100%;
    }

    .filter-wrap,
    .filter-btn{
        width:100%;
    }

    .filter-menu{
        left:0;
        right:auto;
        width:100%;
    }

    .analytics-grid{
        grid-template-columns:1fr;
    }

    .hour-grid{
        grid-template-columns:repeat(12,1fr);
    }

    .live-layout{
        grid-template-columns:1fr;
    }

    .dashboard-grid{
        grid-template-columns:1fr;
    }

    .report-grid{
        grid-template-columns:1fr;
    }
}

@media(min-width:901px) and (max-width:1180px){
    .top-bar{
        align-items:flex-start;
        flex-direction:column;
    }

    .dashboard-actions{
        width:100%;
        justify-content:flex-start;
        min-width:0;
    }

    .search-box{
        width:min(420px,60vw);
    }
}

/* TABLE */

.table-wrap{
    background:var(--panel);
    border:1px solid var(--border);
    border-radius:8px;
    padding:20px;
    overflow-x:auto;
    box-shadow:var(--shadow);
}

table{
    width:100%;
    border-collapse:collapse;
    min-width:760px;
}

th, td{
    padding:14px;
    border-bottom:1px solid rgba(255,255,255,0.08);
    text-align:left;
    vertical-align:middle;
}

th{
    color:#bae6fd;
    font-size:12px;
    text-transform:uppercase;
    letter-spacing:0.04em;
    background:rgba(2,6,23,0.32);
    position:sticky;
    top:0;
    z-index:1;
}

tbody tr{
    transition:0.16s ease;
}

tbody tr:hover{
    background:rgba(56,189,248,0.08);
}

.plate-cell{
    display:inline-flex;
    align-items:center;
    gap:10px;
    min-height:34px;
}

.plate-text{
    color:var(--green);
    font-weight:bold;
}

.speed{
    color:var(--yellow);
    font-weight:bold;
}

.thumb{
    width:80px;
    height:52px;
    object-fit:cover;
    border-radius:8px;
    cursor:pointer;
    transition:0.18s ease;
    border:1px solid var(--border);
    box-shadow:0 10px 24px rgba(0,0,0,0.22);
}

.thumb:hover{
    transform:scale(1.04);
    opacity:0.9;
}

.image-modal{
    position:fixed;
    inset:0;
    display:none;
    align-items:center;
    justify-content:center;
    padding:34px;
    background:rgba(2,6,23,0.88);
    z-index:500;
    backdrop-filter:blur(9px);
    overflow:auto;
}

.image-modal.open{
    display:flex;
}

.image-modal img{
    max-width:min(92vw,1100px);
    max-height:88vh;
    border-radius:8px;
    border:1px solid var(--border-strong);
    box-shadow:0 30px 80px rgba(0,0,0,0.65);
    cursor:zoom-in;
    transform-origin:center center;
    transition:transform 0.18s ease;
}

.image-modal img.zoomed{
    cursor:zoom-out;
    max-width:none;
    max-height:none;
}

.modal-close{
    position:absolute;
    top:22px;
    right:26px;
    width:42px;
    height:42px;
    border:none;
    border-radius:8px;
    background:rgba(15,23,42,0.92);
    color:white;
    font-size:26px;
    line-height:1;
    cursor:pointer;
    border:1px solid var(--border);
}

.modal-close:hover{
    background:var(--blue-deep);
}

.edit-btn{
    background:linear-gradient(135deg,#2563eb,#0284c7);
    color:white;
    border:none;
    padding:8px 12px;
    border-radius:8px;
    cursor:pointer;
    opacity:0;
    pointer-events:none;
    transform:translateX(-4px);
    transition:0.18s ease;
}

.plate-cell:hover .edit-btn,
tr:hover .plate-cell .edit-btn,
.plate-cell:focus-within .edit-btn{
    opacity:1;
    pointer-events:auto;
    transform:translateX(0);
}

.edit-btn:hover{
    background:#1d4ed8;
}
</style>
</head>

<body>

<button class="toggle-btn" onclick="toggleSidebar()">☰</button>

<div class="sidebar" id="sidebar">
    <img src="/logo">
    <h2>ABUAD Traffic Roadwatch</h2>

    <button class="menu-btn active" data-section="dashboard" onclick="showSection('dashboard')">Dashboard</button>
    <button class="menu-btn" data-section="live" onclick="showSection('live')">Live Feed</button>
    <button class="menu-btn" data-section="analytics" onclick="showSection('analytics')">Analytics</button>
    <button class="menu-btn" data-section="violations" onclick="showSection('violations')">Violations</button>
    <button class="menu-btn" data-section="history" onclick="showSection('history')">Plate History</button>
    <button class="menu-btn" data-section="speed" onclick="showSection('speed')">Speed Leaderboard</button>
    <button class="menu-btn" data-section="reports" onclick="showSection('reports')">Reports</button>
    <button class="menu-btn" data-section="settings" onclick="showSection('settings')">System Settings</button>
</div>

<div class="main" id="main">

    <section class="view active" id="dashboardView">
        <div class="top-bar">
            <h1>Dashboard</h1>

            <div class="dashboard-actions">
                <input
                    type="text"
                    id="searchInput"
                    class="search-box"
                    placeholder="Search plate..."
                    onkeyup="filterTable()"
                >

                <div class="filter-wrap">
                    <button class="filter-btn" onclick="toggleFilterMenu()">Filters</button>
                    <div class="filter-menu" id="filterMenu">
                        <label class="filter-label" for="makeFilter">Car Make</label>
                        <select class="filter-select" id="makeFilter" onchange="filterTable()">
                            <option value="">All car makes</option>
                        </select>

                        <label class="filter-check">
                            <input type="checkbox" id="speedSortFilter" onchange="filterTable()">
                            Speed highest to lowest
                        </label>
                    </div>
                </div>
            </div>
        </div>

        <div class="cards" id="metricCards"></div>

        <div class="dashboard-grid">
            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Plate</th>
                            <th>Speed</th>
                            <th>Timestamp</th>
                            <th>Evidence</th>
                            <th>FRSC Result</th>
                        </tr>
                    </thead>
                    <tbody id="tableRows"></tbody>
                </table>
            </div>

            <div class="map-panel">
                <div class="chart-title">Detection Map</div>
                <div class="small-map" id="dashboardMap" onclick="openDashboardMapModal()"></div>
                <div class="map-meta">
                    <span id="dashboardMapCount">0 pins</span>
                    <span>Click map to enlarge</span>
                </div>
            </div>
        </div>
    </section>

    <section class="view" id="analyticsView">
        <div class="top-bar">
            <h1>Analytics</h1>
        </div>

        <div class="cards" id="analyticsCards"></div>

        <div class="analytics-grid">
            <div class="chart-card">
                <div class="chart-title">Violations vs Non Violations</div>
                <div class="pie-row">
                    <div class="pie-chart" id="violationPie"></div>
                    <div id="violationLegend"></div>
                </div>
            </div>

            <div class="chart-card">
                <div class="chart-title">Speed Distribution</div>
                <div id="speedDistribution"></div>
            </div>

            <div class="chart-card wide">
                <div class="chart-title">Traffic Volume by Hour</div>
                <div class="hour-grid" id="hourlyVolume"></div>
            </div>

            <div class="chart-card">
                <div class="chart-title">Most Active Traffic Periods</div>
                <div id="activePeriods"></div>
            </div>

            <div class="chart-card">
                <div class="chart-title">Most Likely Rush Hour Prediction</div>
                <div id="rushPrediction"></div>
            </div>

            <div class="chart-card wide">
                <div class="chart-title">Most Detected Plates</div>
                <div class="plate-list" id="topPlates"></div>
            </div>

            <div class="chart-card wide">
                <div class="chart-title">Traffic and Violation Heatmap</div>
                <div class="heat-map" id="analyticsHeatMap" onclick="openHeatMapModal()"></div>
                <div class="map-meta">
                    <span id="heatMapCount">0 GPS points</span>
                    <span>Click map to enlarge</span>
                </div>
            </div>
        </div>
    </section>

    <section class="view" id="liveView">
        <div class="top-bar">
            <h1>Live Feed</h1>
        </div>

        <div class="live-layout">
            <div class="feed-panel">
                <div class="feed-frame" onclick="openLiveModal()">
                    <img id="piStream" alt="Live camera stream">
                </div>
                <div class="feed-meta">
                    <div><span class="live-dot"></span>Live</div>
                    <div id="streamSource">Source: --</div>
                </div>
            </div>

            <div class="event-panel">
                <div class="chart-title">Live Event Stream</div>
                <div class="event-list" id="liveEvents"></div>
            </div>
        </div>
    </section>

    <section class="view" id="violationsView">
        <div class="top-bar">
            <h1>Violations</h1>
        </div>

        <div class="cards" id="violationCards"></div>

        <div class="table-wrap">
            <div class="limit-note" id="speedLimitNote"></div>
            <table>
                <thead>
                    <tr>
                        <th>Plate</th>
                        <th>Speed</th>
                        <th>Severity</th>
                        <th>Timestamp</th>
                        <th>Evidence</th>
                    </tr>
                </thead>
                <tbody id="violationRows"></tbody>
            </table>
        </div>

        <div class="violator-chart">
            <div class="chart-title">Violators and Number of Violations</div>
            <div id="violatorBarChart"></div>
        </div>
    </section>

    <section class="view" id="historyView">
        <div class="top-bar">
            <h1>Plate Correction History</h1>
        </div>

        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>Event ID</th>
                        <th>Old Plate</th>
                        <th>New Plate</th>
                        <th>Changed At</th>
                    </tr>
                </thead>
                <tbody id="historyRows"></tbody>
            </table>
        </div>
    </section>

    <section class="view" id="speedView">
        <div class="top-bar">
            <h1>Speed Leaderboard</h1>
        </div>

        <div class="cards" id="speedCards"></div>

        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>Rank</th>
                        <th>Plate</th>
                        <th>Calculated Speed</th>
                        <th>Timestamp</th>
                        <th>Evidence</th>
                    </tr>
                </thead>
                <tbody id="speedRows"></tbody>
            </table>
        </div>
    </section>

    <section class="view" id="reportsView">
        <div class="top-bar">
            <h1>Reports</h1>
        </div>

        <div class="export-actions">
            <a class="export-btn" href="/reports/export/pdf">Export PDF</a>
            <a class="export-btn" href="/reports/export/csv">Export CSV</a>
            <a class="export-btn" href="/reports/export/excel">Export Excel</a>
        </div>

        <div class="report-grid">
            <div class="report-card">
                <div class="chart-title">Daily Report</div>
                <div class="report-list" id="dailyReport"></div>
            </div>

            <div class="report-card">
                <div class="chart-title">Weekly Report</div>
                <div class="report-list" id="weeklyReport"></div>
                <div id="weeklyChart" style="margin-top:18px;"></div>
            </div>

            <div class="report-card">
                <div class="chart-title">Monthly Summary</div>
                <div class="report-list" id="monthlyReport"></div>
                <div id="monthlyChart" style="margin-top:18px;"></div>
            </div>
        </div>
    </section>

    <section class="view" id="settingsView">
        <div class="top-bar">
            <h1>System Settings</h1>
        </div>

        <div class="table-wrap">
            <form class="settings-form" onsubmit="saveSystemSettings(event)">
                <div class="settings-field">
                    <label for="speedLimitInput">Speed Limit (km/h)</label>
                    <input class="settings-input" id="speedLimitInput" type="number" min="1" step="1">
                </div>

                <div class="settings-field">
                    <label for="violationThresholdInput">Violation Threshold (km/h)</label>
                    <input class="settings-input" id="violationThresholdInput" type="number" min="1" step="1">
                </div>

                <div class="settings-note">
                    These thresholds update the dashboard metrics, analytics, violations, reports, map severity, and future calculations.
                </div>

                <button class="export-btn" type="submit">Save Settings</button>
                <div class="settings-status" id="settingsStatus"></div>
            </form>
        </div>
    </section>

</div>

<div class="image-modal" id="imageModal" onclick="closeImageModal()">
    <button class="modal-close" onclick="closeImageModal()">×</button>
    <img id="modalImage" src="" onclick="event.stopPropagation(); toggleImageZoom(event)">
</div>

<div class="live-modal" id="liveModal" onclick="closeLiveModal()">
    <button class="modal-close" onclick="closeLiveModal()">×</button>
    <img id="largePiStream" alt="Enlarged live camera stream" onclick="event.stopPropagation()">
</div>

<div class="map-modal" id="heatMapModal" onclick="closeHeatMapModal()">
    <button class="modal-close" onclick="closeHeatMapModal()">×</button>
    <div class="modal-map" id="expandedHeatMap" onclick="event.stopPropagation()"></div>
</div>

<div class="map-modal" id="dashboardMapModal" onclick="closeDashboardMapModal()">
    <button class="modal-close" onclick="closeDashboardMapModal()">×</button>
    <div class="modal-map" id="expandedDashboardMap" onclick="event.stopPropagation()"></div>
</div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet.heat/0.2.0/leaflet-heat.js"></script>
<script>

let dashboardMap = null;
let dashboardMarkers = [];
let analyticsHeatMap = null;
let analyticsHeatLayer = null;
let expandedHeatMap = null;
let expandedHeatLayer = null;
let expandedDashboardMap = null;
let expandedDashboardMarkers = [];
let latestMapPoints = [];
let dashboardEvents = [];
const ABUAD_CENTER = [7.6049, 5.3097];

function toggleSidebar(){
    document.getElementById("sidebar").classList.toggle("hidden");
    document.getElementById("main").classList.toggle("full");
}

function showSection(section){
    document.getElementById("dashboardView").classList.remove("active");
    document.getElementById("analyticsView").classList.remove("active");
    document.getElementById("liveView").classList.remove("active");
    document.getElementById("violationsView").classList.remove("active");
    document.getElementById("historyView").classList.remove("active");
    document.getElementById("speedView").classList.remove("active");
    document.getElementById("reportsView").classList.remove("active");
    document.getElementById("settingsView").classList.remove("active");
    document.getElementById(`${section}View`).classList.add("active");

    document.querySelectorAll(".menu-btn").forEach(button => {
        button.classList.toggle("active", button.dataset.section === section);
    });

    if(section === "live"){
        startLiveFeed();
        loadLiveEvents();
    } else {
        stopLiveFeed();
    }

    if(section === "analytics"){
        loadAnalytics();
        loadMapPoints();
    }

    if(section === "violations"){
        loadViolations();
    }

    if(section === "history"){
        loadPlateHistory();
    }

    if(section === "dashboard"){
        loadMapPoints();
    }

    if(section === "speed"){
        loadSpeedLeaderboard();
    }

    if(section === "reports"){
        loadReports();
    }

    if(section === "settings"){
        loadSystemSettings();
    }
}

function createBaseMap(elementId, zoom=15){
    const map = L.map(elementId).setView(ABUAD_CENTER, zoom);

    const topoLayer = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
        maxZoom: 17,
        attribution: "Map data: &copy; OpenStreetMap contributors, SRTM | Map style: &copy; OpenTopoMap"
    });

    const satelliteLayer = L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        {
            maxZoom: 19,
            attribution: "Tiles &copy; Esri, Maxar, Earthstar Geographics, and the GIS User Community"
        }
    );

    const labelsLayer = L.tileLayer(
        "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        {
            maxZoom: 19,
            attribution: "Labels &copy; Esri"
        }
    );

    const hybridLayer = L.layerGroup([satelliteLayer, labelsLayer]);
    hybridLayer.addTo(map);

    L.control.layers(
        {
            "Satellite": hybridLayer,
            "Street/Topo": topoLayer
        },
        {},
        { collapsed: true }
    ).addTo(map);

    return map;
}

function ensureDashboardMap(){
    if(!dashboardMap){
        dashboardMap = createBaseMap("dashboardMap", 15);
    }

    setTimeout(() => dashboardMap.invalidateSize(), 80);
}

function ensureAnalyticsHeatMap(){
    if(!analyticsHeatMap){
        analyticsHeatMap = createBaseMap("analyticsHeatMap", 15);
    }

    setTimeout(() => analyticsHeatMap.invalidateSize(), 80);
}

async function loadMapPoints(){
    if(typeof L === "undefined"){
        return;
    }

    const response = await fetch("/map_points");
    const data = await response.json();
    latestMapPoints = data.points || [];

    renderDashboardMap(latestMapPoints);
    renderAnalyticsHeatMap(latestMapPoints);
}

function renderDashboardMap(points){
    ensureDashboardMap();
    dashboardMarkers = addDetectionMarkers(dashboardMap, dashboardMarkers, points);

    document.getElementById("dashboardMapCount").innerText = `${points.length} pins`;
    fitMapToPoints(dashboardMap, points);

    if(expandedDashboardMap){
        renderExpandedDashboardMap(points);
    }
}

function addDetectionMarkers(map, markers, points){
    markers.forEach(marker => marker.remove());
    const newMarkers = [];

    points.forEach(point => {
        const marker = L.marker([point.latitude, point.longitude])
            .bindPopup(`
                <strong>${point.plate}</strong><br>
                Speed: ${speedText(point.speed || point.speed_value)}<br>
                Severity: ${point.severity}<br>
                ${point.timestamp || ""}
            `)
            .addTo(map);

        newMarkers.push(marker);
    });

    return newMarkers;
}

function renderExpandedDashboardMap(points){
    expandedDashboardMarkers = addDetectionMarkers(
        expandedDashboardMap,
        expandedDashboardMarkers,
        points
    );

    fitMapToPoints(expandedDashboardMap, points);
}

function renderAnalyticsHeatMap(points){
    ensureAnalyticsHeatMap();
    const heatPoints = points.map(point => [
        point.latitude,
        point.longitude,
        point.intensity
    ]);

    if(analyticsHeatLayer){
        analyticsHeatLayer.remove();
    }

    if(typeof L.heatLayer === "function"){
        analyticsHeatLayer = L.heatLayer(heatPoints, {
            radius: 28,
            blur: 18,
            maxZoom: 18,
            gradient: {
                0.25: "#38bdf8",
                0.5: "#facc15",
                0.75: "#fb923c",
                1: "#ef4444"
            }
        }).addTo(analyticsHeatMap);
    }

    document.getElementById("heatMapCount").innerText = `${points.length} GPS points`;
    fitMapToPoints(analyticsHeatMap, points);
}

function fitMapToPoints(map, points){
    if(points.length){
        const bounds = L.latLngBounds(points.map(point => [point.latitude, point.longitude]));
        map.fitBounds(bounds.pad(0.22), {maxZoom: 17});
    } else {
        map.setView(ABUAD_CENTER, 15);
    }
}

async function startLiveFeed(){
    const stream = document.getElementById("piStream");

    if(!stream.src){
        stream.src = `/video_feed?ts=${Date.now()}`;
    }

    try{
        const response = await fetch("/live_feed/status");
        const data = await response.json();
        document.getElementById("streamSource").innerText = `Source: ${data.source}`;
    } catch(error){
        document.getElementById("streamSource").innerText = "Source: unavailable";
    }
}

function stopLiveFeed(){
    const stream = document.getElementById("piStream");
    stream.removeAttribute("src");
    closeLiveModal();
}

async function loadMetrics(){
    const response = await fetch("/analytics/core");
    const data = await response.json();

    document.getElementById("metricCards").innerHTML = `
        <div class="card">
            <div class="card-title">Total Events</div>
            <div class="card-value">${data.total}</div>
        </div>

        <div class="card">
            <div class="card-title">Average Speed</div>
            <div class="card-value">${data.avg} km/h</div>
        </div>

        <div class="card">
            <div class="card-title">Maximum Speed</div>
            <div class="card-value">${data.max} km/h</div>
        </div>

        <div class="card">
            <div class="card-title">Violations</div>
            <div class="card-value">${data.violations}</div>
        </div>
    `;
}

async function loadAnalytics(){
    const response = await fetch("/analytics/details");
    const data = await response.json();

    document.getElementById("analyticsCards").innerHTML = `
        <div class="card">
            <div class="card-title">Plate Detections</div>
            <div class="card-value">${data.detections}</div>
        </div>

        <div class="card">
            <div class="card-title">Unique Plates</div>
            <div class="card-value">${data.unique_plates}</div>
        </div>

        <div class="card">
            <div class="card-title">First Detection</div>
            <div class="card-value" style="font-size:16px;">${data.first_detection || "N/A"}</div>
        </div>

        <div class="card">
            <div class="card-title">Latest Detection</div>
            <div class="card-value" style="font-size:16px;">${data.latest_detection || "N/A"}</div>
        </div>
    `;

    renderViolationPie(data.violations, data.non_violations);
    renderBarChart("speedDistribution", data.speed_distribution);
    renderHourlyVolume(data.hourly_volume);
    renderBarChart("activePeriods", data.active_periods);
    renderRushPrediction(data.rush_hour_prediction);
    renderTopPlates(data.top_plates);
}

function renderViolationPie(violations, nonViolations){
    const total = violations + nonViolations;
    const violationDegrees = total ? (violations / total) * 360 : 0;
    const pie = document.getElementById("violationPie");

    pie.style.background = `
        conic-gradient(
            #ef4444 0deg ${violationDegrees}deg,
            #22c55e ${violationDegrees}deg 360deg
        )
    `;

    document.getElementById("violationLegend").innerHTML = `
        <div class="legend-item">
            <span class="legend-swatch" style="background:#ef4444;"></span>
            <span>Violations: ${violations}</span>
        </div>
        <div class="legend-item">
            <span class="legend-swatch" style="background:#22c55e;"></span>
            <span>Non violations: ${nonViolations}</span>
        </div>
        <div class="muted">Based on ${total} plate detections</div>
    `;
}

function renderBarChart(elementId, values){
    const entries = Object.entries(values);
    const maxValue = Math.max(...entries.map(([, value]) => value), 1);

    document.getElementById(elementId).innerHTML = entries.map(([label, value]) => `
        <div class="bar-row">
            <div>${label}</div>
            <div class="bar-track">
                <div class="bar-fill" style="width:${(value / maxValue) * 100}%;"></div>
            </div>
            <div>${value}</div>
        </div>
    `).join("");
}

function ordinalDay(day){
    if(day % 100 >= 11 && day % 100 <= 13){
        return `${day}th`;
    }

    const suffix = {1: "st", 2: "nd", 3: "rd"}[day % 10] || "th";
    return `${day}${suffix}`;
}

function dashboardDayLabel(timestamp){
    const date = new Date(timestamp);

    if(Number.isNaN(date.getTime())){
        return "Unknown Date";
    }

    const day = date.toLocaleDateString("en-US", {weekday: "long"});
    const month = date.toLocaleDateString("en-US", {month: "long"});
    return `${day}, ${ordinalDay(date.getDate())} ${month} ${date.getFullYear()}`;
}

function carMakeFromFrsc(frscResult){
    const match = String(frscResult || "").match(/Car Make:\\s*([^\\n\\r]+)/i);
    return match ? match[1].trim() : "";
}

function speedNumber(speed){
    const match = String(speed || "").match(/\\d+/);
    return match ? parseInt(match[0], 10) : 0;
}

function speedText(speed){
    const value = speedNumber(speed);
    return value ? `${value} km/h` : "";
}

function toggleFilterMenu(){
    document.getElementById("filterMenu").classList.toggle("open");
}

function populateMakeFilter(events){
    const select = document.getElementById("makeFilter");
    const currentValue = select.value;
    const makes = [...new Set(events.map(item => carMakeFromFrsc(item.frsc_result)).filter(Boolean))]
        .sort((a, b) => a.localeCompare(b));

    select.innerHTML = `<option value="">All car makes</option>` + makes.map(make => `
        <option value="${make}">${make}</option>
    `).join("");

    if(makes.includes(currentValue)){
        select.value = currentValue;
    }
}

function renderHourlyVolume(values){
    const entries = Object.entries(values);
    const maxValue = Math.max(...entries.map(([, value]) => value), 1);

    document.getElementById("hourlyVolume").innerHTML = entries.map(([label, value]) => {
        const shortLabel = label.slice(0, 2);
        const height = Math.max((value / maxValue) * 150, value ? 8 : 3);

        return `
            <div class="hour-bar" title="${label} - ${value} detections">
                <div class="hour-fill" style="height:${height}px;"></div>
                <span>${shortLabel}</span>
            </div>
        `;
    }).join("");
}

function renderRushPrediction(prediction){
    document.getElementById("rushPrediction").innerHTML = `
        <div class="prediction-box">
            <div>
                <div class="muted">Likeliest rush hour</div>
                <div class="prediction-main">${prediction.hour}</div>
                <div class="muted">${prediction.period} period</div>
            </div>
            <div>
                <div class="card-value">${prediction.count}</div>
                <div class="muted">detections</div>
            </div>
        </div>
    `;
}

function renderTopPlates(plates){
    const topPlates = plates.length ? plates : [{plate: "No detections yet", count: 0}];

    document.getElementById("topPlates").innerHTML = topPlates.map(item => `
        <div class="plate-stat">
            <strong>${item.plate}</strong>
            <span>${item.count} detections</span>
        </div>
    `).join("");
}

async function loadViolations(){
    const response = await fetch("/violations/details");
    const data = await response.json();
    const highestSpeed = data.violations.length ? data.violations[0].speed_value : 0;

    document.getElementById("violationCards").innerHTML = `
        <div class="card">
            <div class="card-title">School Speed Limit</div>
            <div class="card-value">${data.speed_limit} km/h</div>
        </div>

        <div class="card">
            <div class="card-title">Violation Threshold</div>
            <div class="card-value">${data.violation_threshold} km/h</div>
        </div>

        <div class="card">
            <div class="card-title">Total Violations</div>
            <div class="card-value">${data.total}</div>
        </div>

        <div class="card">
            <div class="card-title">Highest Speed</div>
            <div class="card-value">${highestSpeed} km/h</div>
        </div>
    `;

    document.getElementById("speedLimitNote").innerText =
        `Acceptable school-zone speed is ${data.speed_limit} km/h. Anything above ${data.violation_threshold} km/h is treated as a pedestrian-risk violation.`;

    renderViolationRows(data.violations);
    renderBarChart("violatorBarChart", data.violator_counts);
}

function renderViolationRows(violations){
    const rows = document.getElementById("violationRows");

    rows.innerHTML = violations.length ? violations.map(item => {
        const imageHtml = item.image_url ? `
            <img
                class="thumb"
                src="${item.image_url}"
                onclick='openImageModal(${JSON.stringify(item.image_url)})'
            >
        ` : "";
        const severityClass = `severity-${item.severity.toLowerCase()}`;

        return `
            <tr>
                <td><span class="plate-text">${item.plate}</span></td>
                <td class="speed">${speedText(item.speed || item.speed_value)}</td>
                <td><span class="severity-badge ${severityClass}">${item.severity}</span></td>
                <td>${item.timestamp || ""}</td>
                <td>${imageHtml}</td>
            </tr>
        `;
    }).join("") : `
        <tr>
            <td colspan="5" class="muted">No violations above the school-zone speed limit yet</td>
        </tr>
    `;
}

async function loadSpeedLeaderboard(){
    const response = await fetch("/speed_leaderboard");
    const data = await response.json();
    const leaders = data.leaders || [];
    const highestSpeed = leaders.length ? leaders[0].speed_value : 0;

    document.getElementById("speedCards").innerHTML = `
        <div class="card">
            <div class="card-title">Leaderboard Entries</div>
            <div class="card-value">${leaders.length}</div>
        </div>

        <div class="card">
            <div class="card-title">Highest Calculated Speed</div>
            <div class="card-value">${highestSpeed} km/h</div>
        </div>
    `;

    document.getElementById("speedRows").innerHTML = leaders.length ? leaders.map((item, index) => {
        const rank = index + 1;
        const rankClass = rank === 1 ? "rank-gold" : rank === 2 ? "rank-silver" : rank === 3 ? "rank-bronze" : "";
        const rankHtml = rank <= 3
            ? `<span class="rank-badge trophy-rank ${rankClass}"><span class="trophy-handles"></span><span class="rank-number">${rank}</span></span>`
            : `<span class="rank-badge">${rank}</span>`;
        const imageHtml = item.image_url ? `
            <img
                class="thumb"
                src="${item.image_url}"
                onclick='openImageModal(${JSON.stringify(item.image_url)})'
            >
        ` : "";

        return `
            <tr>
                <td>${rankHtml}</td>
                <td><span class="plate-text">${item.plate}</span></td>
                <td><span class="leaderboard-speed">${speedText(item.speed_value)}</span></td>
                <td>${item.timestamp || ""}</td>
                <td>${imageHtml}</td>
            </tr>
        `;
    }).join("") : `
        <tr>
            <td colspan="5" class="muted">No speed detections yet</td>
        </tr>
    `;
}

async function loadPlateHistory(){
    const response = await fetch("/plate_corrections");
    const data = await response.json();

    document.getElementById("historyRows").innerHTML = data.length ? data.map(item => `
        <tr>
            <td>${item.event_id || ""}</td>
            <td><span class="plate-text">${item.old_plate || ""}</span></td>
            <td><span class="plate-text">${item.new_plate || ""}</span></td>
            <td>${item.changed_at || ""}</td>
        </tr>
    `).join("") : `
        <tr>
            <td colspan="4" class="muted">No manual plate corrections yet</td>
        </tr>
    `;
}

async function loadSystemSettings(){
    const response = await fetch("/system_settings");
    const data = await response.json();

    document.getElementById("speedLimitInput").value = data.speed_limit;
    document.getElementById("violationThresholdInput").value = data.violation_threshold;
}

async function saveSystemSettings(event){
    event.preventDefault();

    const speedLimit = document.getElementById("speedLimitInput").value;
    const violationThreshold = document.getElementById("violationThresholdInput").value;
    const status = document.getElementById("settingsStatus");

    const response = await fetch("/system_settings", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            speed_limit: speedLimit,
            violation_threshold: violationThreshold
        })
    });
    const data = await response.json();

    if(response.ok){
        status.innerText = "Settings saved";
        loadMetrics();
        loadAnalytics();
        loadViolations();
        loadReports();
        loadMapPoints();
    } else {
        status.innerText = data.message || "Unable to save settings";
    }
}

async function loadReports(){
    const response = await fetch("/reports/data");
    const data = await response.json();

    document.getElementById("dailyReport").innerHTML = `
        <div class="report-line"><span>Vehicles today</span><strong>${data.daily.vehicles_today}</strong></div>
        <div class="report-line"><span>Violations</span><strong>${data.daily.violations}</strong></div>
        <div class="report-line"><span>Highest speed</span><strong>${data.daily.highest_speed} km/h</strong></div>
        <div class="report-line"><span>Most common plate</span><strong>${data.daily.most_common_plate}</strong></div>
    `;

    document.getElementById("weeklyReport").innerHTML = `
        <div class="report-line"><span>Vehicles this week</span><strong>${data.weekly.vehicles}</strong></div>
        <div class="report-line"><span>Violations</span><strong>${data.weekly.violations}</strong></div>
        <div class="report-line"><span>Highest speed</span><strong>${data.weekly.highest_speed} km/h</strong></div>
    `;

    document.getElementById("monthlyReport").innerHTML = `
        <div class="report-line"><span>Vehicles this month</span><strong>${data.monthly.vehicles}</strong></div>
        <div class="report-line"><span>Violations</span><strong>${data.monthly.violations}</strong></div>
        <div class="report-line"><span>Highest speed</span><strong>${data.monthly.highest_speed} km/h</strong></div>
    `;

    renderBarChart("weeklyChart", data.weekly.chart);
    renderBarChart("monthlyChart", data.monthly.chart);
}

async function loadEvents(){
    const response = await fetch("/events");
    const data = await response.json();

    dashboardEvents = data;
    populateMakeFilter(dashboardEvents);
    renderDashboardRows(applyDashboardFilters(dashboardEvents));
}

function applyDashboardFilters(events){
    const input = document.getElementById("searchInput").value.toUpperCase();
    const makeFilter = document.getElementById("makeFilter").value;
    const sortBySpeed = document.getElementById("speedSortFilter").checked;

    let filtered = events.filter(item => {
        const plate = String(item.plate || "").toUpperCase();
        const make = carMakeFromFrsc(item.frsc_result);

        return plate.includes(input) && (!makeFilter || make === makeFilter);
    });

    if(sortBySpeed){
        filtered = [...filtered].sort((a, b) => speedNumber(b.speed) - speedNumber(a.speed));
    }

    return filtered;
}

function renderDashboardRows(data){
    const tbody = document.getElementById("tableRows");
    tbody.innerHTML = "";
    let currentDay = "";

    for(const item of data){

        let imageHtml = "";
        const dayLabel = dashboardDayLabel(item.timestamp);

        if(item.evidence_image){
            imageHtml = `
                <img
                    class="thumb"
                    src="/files/${item.event_id}/${item.evidence_image}"
                    onclick='openImageModal(${JSON.stringify(`/files/${item.event_id}/${item.evidence_image}`)})'
                >
            `;
        }

        if(dayLabel !== currentDay){
            currentDay = dayLabel;
            tbody.innerHTML += `
                <tr class="date-divider">
                    <td colspan="5">${dayLabel}</td>
                </tr>
            `;
        }

        tbody.innerHTML += `
            <tr>
                <td>
                    <div class="plate-cell">
                        <span class="plate-text">${item.plate || ""}</span>
                        <button
                            class="edit-btn"
                            onclick='editPlate(${JSON.stringify(item.event_id || "")}, ${JSON.stringify(item.plate || "")})'
                        >
                            Edit
                        </button>
                    </div>
                </td>
                <td class="speed">${speedText(item.speed)}</td>
                <td>${item.timestamp || ""}</td>
                <td>${imageHtml}</td>
                <td style="white-space:pre-line;">${item.frsc_result || ""}</td>
            </tr>
        `;
    }
}

async function loadLiveEvents(){
    const response = await fetch("/events");
    const data = await response.json();
    const liveEvents = document.getElementById("liveEvents");
    const recent = data.slice(0, 8);

    liveEvents.innerHTML = recent.length ? recent.map(item => `
        <div class="event-item">
            <div class="event-main">
                <span>${item.plate || "Unknown"}</span>
                <span class="speed">${speedText(item.speed)}</span>
            </div>
            <div class="event-time">${item.timestamp || ""}</div>
        </div>
    `).join("") : `<div class="muted">No detections yet</div>`;
}

let evidenceZoom = 1;

function setZoomOriginFromEvent(event){
    const modalImage = document.getElementById("modalImage");
    const rect = modalImage.getBoundingClientRect();

    if(!rect.width || !rect.height){
        modalImage.style.transformOrigin = "center center";
        return;
    }

    const originX = Math.max(0, Math.min(100, ((event.clientX - rect.left) / rect.width) * 100));
    const originY = Math.max(0, Math.min(100, ((event.clientY - rect.top) / rect.height) * 100));
    modalImage.style.transformOrigin = `${originX}% ${originY}%`;
}

function setImageZoom(scale, event = null){
    const modalImage = document.getElementById("modalImage");

    if(event && scale > evidenceZoom){
        setZoomOriginFromEvent(event);
    }

    evidenceZoom = Math.max(1, Math.min(4, scale));
    modalImage.style.transform = `scale(${evidenceZoom})`;
    modalImage.classList.toggle("zoomed", evidenceZoom > 1);
    modalImage.style.cursor = evidenceZoom > 1 ? "zoom-out" : "zoom-in";
}

function toggleImageZoom(event){
    event.stopPropagation();
    setImageZoom(evidenceZoom > 1 ? 1 : 2.4, event);
}

function openImageModal(imageSrc){
    const modal = document.getElementById("imageModal");
    const modalImage = document.getElementById("modalImage");

    modalImage.src = imageSrc;
    modalImage.style.transformOrigin = "center center";
    setImageZoom(1);
    modal.classList.add("open");
}

function closeImageModal(){
    const modal = document.getElementById("imageModal");
    const modalImage = document.getElementById("modalImage");

    modal.classList.remove("open");
    modalImage.src = "";
    setImageZoom(1);
}

document.getElementById("modalImage").addEventListener("wheel", event => {
    event.preventDefault();
    event.stopPropagation();
    const delta = event.deltaY < 0 ? 0.25 : -0.25;
    setImageZoom(evidenceZoom + delta, event);
});

function openLiveModal(){
    const stream = document.getElementById("piStream");
    const largeStream = document.getElementById("largePiStream");

    if(!stream.src){
        startLiveFeed();
    }

    largeStream.src = `/video_feed?large=1&ts=${Date.now()}`;
    document.getElementById("liveModal").classList.add("open");
}

function closeLiveModal(){
    const modal = document.getElementById("liveModal");
    const largeStream = document.getElementById("largePiStream");

    modal.classList.remove("open");
    largeStream.removeAttribute("src");
}

function openDashboardMapModal(){
    document.getElementById("dashboardMapModal").classList.add("open");

    setTimeout(() => {
        if(!expandedDashboardMap){
            expandedDashboardMap = createBaseMap("expandedDashboardMap", 16);
        }

        expandedDashboardMap.invalidateSize();
        renderExpandedDashboardMap(latestMapPoints);
    }, 80);
}

function closeDashboardMapModal(){
    document.getElementById("dashboardMapModal").classList.remove("open");
}

function openHeatMapModal(){
    document.getElementById("heatMapModal").classList.add("open");

    setTimeout(() => {
        if(!expandedHeatMap){
            expandedHeatMap = createBaseMap("expandedHeatMap", 16);
        }

        expandedHeatMap.invalidateSize();

        if(expandedHeatLayer){
            expandedHeatLayer.remove();
        }

        if(typeof L.heatLayer === "function"){
            expandedHeatLayer = L.heatLayer(
                latestMapPoints.map(point => [point.latitude, point.longitude, point.intensity]),
                {
                    radius: 38,
                    blur: 24,
                    maxZoom: 18,
                    gradient: {
                        0.25: "#38bdf8",
                        0.5: "#facc15",
                        0.75: "#fb923c",
                        1: "#ef4444"
                    }
                }
            ).addTo(expandedHeatMap);
        }

        fitMapToPoints(expandedHeatMap, latestMapPoints);
    }, 80);
}

function closeHeatMapModal(){
    document.getElementById("heatMapModal").classList.remove("open");
}

async function editPlate(eventId, currentPlate){
    const newPlate = prompt("Enter correct plate:", currentPlate);

    if(!newPlate){
        return;
    }

    const response = await fetch("/update_plate", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            event_id: eventId,
            plate: newPlate
        })
    });

    const result = await response.json();

    if(result.status === "updated"){
        alert("Plate updated and FRSC rechecked successfully");
        loadEvents();
        loadMetrics();
        loadAnalytics();
        loadViolations();
        loadPlateHistory();
        loadSpeedLeaderboard();
        loadReports();
    } else {
        alert("Update failed");
    }
}

function filterTable(){
    renderDashboardRows(applyDashboardFilters(dashboardEvents));
}

loadMetrics();
loadEvents();
loadAnalytics();
loadViolations();
loadPlateHistory();
loadSpeedLeaderboard();
loadReports();
loadSystemSettings();
loadMapPoints();
setInterval(loadEvents, 3000);
setInterval(loadMetrics, 3000);
setInterval(loadMapPoints, 5000);
setInterval(() => {
    if(document.getElementById("analyticsView").classList.contains("active")){
        loadAnalytics();
    }
}, 3000);
setInterval(() => {
    if(document.getElementById("liveView").classList.contains("active")){
        loadLiveEvents();
    }
}, 3000);
setInterval(() => {
    if(document.getElementById("violationsView").classList.contains("active")){
        loadViolations();
    }
}, 3000);
setInterval(() => {
    if(document.getElementById("historyView").classList.contains("active")){
        loadPlateHistory();
    }
}, 3000);
setInterval(() => {
    if(document.getElementById("speedView").classList.contains("active")){
        loadSpeedLeaderboard();
    }
}, 3000);
setInterval(() => {
    if(document.getElementById("reportsView").classList.contains("active")){
        loadReports();
    }
}, 5000);

</script>

</body>
</html>
"""


# =====================================================
# START
# =====================================================

init_db()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5001,
        debug=False
    )
