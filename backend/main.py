from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from datetime import datetime, timedelta, time as dtime
from typing import Dict, Any, Optional
import sqlite3
import json
import os
import time
import threading

app = FastAPI(title="Citraverse Backend", version="4.0 (Vision->Dashboard Bridge)")

# -----------------------------
# CORS (for local dashboard)
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # demo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, "citraverse.db")

# Demo rule timing (replace with 4 hours in real product)
DIAPER_OVERDUE_SECONDS_DEMO = 30

# Medicine windows (edit as needed)
MED_WINDOWS = [
    ("Morning", dtime(7, 0), dtime(10, 0)),
    ("Afternoon", dtime(12, 30), dtime(15, 30)),
    ("Night", dtime(19, 0), dtime(22, 0)),
]

# -----------------------------
# Vision -> Backend frame bridge
# -----------------------------
LATEST_JPEG: Optional[bytes] = None
LATEST_JPEG_TS: float = 0.0
JPEG_LOCK = threading.Lock()

@app.post("/vision_frame")
async def vision_frame(request: Request):
    """
    Vision AI POSTs raw JPEG bytes here.
    Backend stores latest frame in memory for dashboard streaming.
    """
    global LATEST_JPEG, LATEST_JPEG_TS
    data = await request.body()
    if not data:
        return JSONResponse({"ok": False, "message": "empty body"}, status_code=400)

    with JPEG_LOCK:
        LATEST_JPEG = data
        LATEST_JPEG_TS = time.time()

    return {"ok": True}

def vision_mjpeg_generator():
    """
    Streams the latest Vision AI JPEG as MJPEG for the dashboard.
    """
    while True:
        with JPEG_LOCK:
            frame = LATEST_JPEG

        if frame is None:
            time.sleep(0.05)
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

        time.sleep(0.08)  # ~12 FPS

@app.get("/vision_feed")
def vision_feed():
    """
    Dashboard connects here to view AI-processed output video.
    Backend does NOT open webcam.
    """
    return StreamingResponse(
        vision_mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

# -----------------------------
# DB Helpers
# -----------------------------
def db_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")

def init_db():
    conn = db_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS profile (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        elder_name TEXT,
        pcm_name TEXT,
        physician_name TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS careplan (
        day TEXT PRIMARY KEY,
        breakfast_status TEXT, breakfast_last TEXT,
        medicine_status TEXT, medicine_last TEXT,
        physio_count INTEGER, physio_last TEXT,
        reading_status TEXT, reading_last TEXT,
        stimulation_status TEXT, stimulation_last TEXT,
        diaper_status TEXT, diaper_last TEXT,
        posture_status TEXT, posture_conf REAL, posture_last TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        time TEXT,
        event TEXT,
        meta_json TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        time TEXT,
        type TEXT,
        message TEXT,
        status TEXT,
        resolved_time TEXT
    )
    """)

    # seed profile if empty
    cur.execute("SELECT COUNT(*) AS c FROM profile")
    if cur.fetchone()["c"] == 0:
        cur.execute(
            "INSERT INTO profile (elder_name, pcm_name, physician_name) VALUES (?, ?, ?)",
            ("Elder Person", "PCM Name", "Dr. Primary Physician")
        )

    conn.commit()
    conn.close()

def get_or_create_today(conn) -> sqlite3.Row:
    day = today_str()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM careplan WHERE day=?", (day,)).fetchone()
    if row:
        return row

    cur.execute("""
    INSERT INTO careplan (
      day,
      breakfast_status, breakfast_last,
      medicine_status, medicine_last,
      physio_count, physio_last,
      reading_status, reading_last,
      stimulation_status, stimulation_last,
      diaper_status, diaper_last,
      posture_status, posture_conf, posture_last
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        day,
        "Pending", None,
        "Pending", None,
        0, None,
        "Pending", None,
        "Pending", None,
        "Pending", None,
        "Unknown", 0.0, None
    ))
    conn.commit()
    return cur.execute("SELECT * FROM careplan WHERE day=?", (day,)).fetchone()

def careplan_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "breakfast": {"status": row["breakfast_status"], "last_update": row["breakfast_last"]},
        "medicine": {"status": row["medicine_status"], "last_update": row["medicine_last"]},
        "physio": {"status": f"{row['physio_count']}/4", "physio_count": row["physio_count"], "last_update": row["physio_last"]},
        "reading": {"status": row["reading_status"], "last_update": row["reading_last"]},
        "stimulation_game": {"status": row["stimulation_status"], "last_update": row["stimulation_last"]},
        "diaper": {"status": row["diaper_status"], "last_update": row["diaper_last"]},
        "posture": {"status": row["posture_status"], "confidence": row["posture_conf"], "last_update": row["posture_last"]},
    }

def add_event(conn, event_name: str, meta: Dict[str, Any]):
    conn.execute(
        "INSERT INTO events (time, event, meta_json) VALUES (?, ?, ?)",
        (now_str(), event_name, json.dumps(meta or {}))
    )
    conn.commit()

def add_alert(conn, alert_type: str, message: str):
    # prevent duplicates
    existing = conn.execute(
        "SELECT 1 FROM alerts WHERE type=? AND status='Active' LIMIT 1",
        (alert_type,)
    ).fetchone()
    if existing:
        return
    conn.execute(
        "INSERT INTO alerts (time, type, message, status, resolved_time) VALUES (?, ?, ?, 'Active', NULL)",
        (now_str(), alert_type, message)
    )
    conn.commit()

def resolve_alert(conn, alert_type: str):
    row = conn.execute(
        "SELECT * FROM alerts WHERE type=? AND status='Active' ORDER BY id DESC LIMIT 1",
        (alert_type,)
    ).fetchone()
    if not row:
        return
    conn.execute(
        "UPDATE alerts SET status='Resolved', resolved_time=? WHERE id=?",
        (now_str(), row["id"])
    )
    conn.commit()

def update_task(conn, key: str, status: str):
    t = now_str()
    day = today_str()
    if key == "breakfast":
        conn.execute("UPDATE careplan SET breakfast_status=?, breakfast_last=? WHERE day=?", (status, t, day))
    elif key == "medicine":
        conn.execute("UPDATE careplan SET medicine_status=?, medicine_last=? WHERE day=?", (status, t, day))
    elif key == "reading":
        conn.execute("UPDATE careplan SET reading_status=?, reading_last=? WHERE day=?", (status, t, day))
    elif key == "stimulation_game":
        conn.execute("UPDATE careplan SET stimulation_status=?, stimulation_last=? WHERE day=?", (status, t, day))
    elif key == "diaper":
        conn.execute("UPDATE careplan SET diaper_status=?, diaper_last=? WHERE day=?", (status, t, day))
    conn.commit()

# -----------------------------
# Rules / Business Logic
# -----------------------------
def rule_engine(conn):
    row = get_or_create_today(conn)

    # Diaper overdue (demo)
    diaper_last = row["diaper_last"]
    if diaper_last:
        last_dt = datetime.strptime(diaper_last, "%Y-%m-%d %H:%M:%S")
        if datetime.now() - last_dt > timedelta(seconds=DIAPER_OVERDUE_SECONDS_DEMO):
            add_alert(conn, "Diaper Overdue", "Diaper not changed within demo interval (represents 4 hours).")

    # Physio incomplete
    if 0 < int(row["physio_count"]) < 4:
        add_alert(conn, "Physio Incomplete", "Physio sessions pending (target: 4).")
    if int(row["physio_count"]) >= 4:
        resolve_alert(conn, "Physio Incomplete")

    # Medicine missed
    now_t = datetime.now().time()
    med_status = row["medicine_status"]
    if med_status == "Taken":
        resolve_alert(conn, "Medicine Missed")
    else:
        for name, start, end in MED_WINDOWS:
            if now_t > end:
                add_alert(conn, "Medicine Missed", f"Medicine not marked taken for {name} window.")
                break

# -----------------------------
# Startup
# -----------------------------
@app.on_event("startup")
def on_startup():
    init_db()

# -----------------------------
# API Endpoints
# -----------------------------
@app.get("/profile")
def get_profile():
    conn = db_conn()
    row = conn.execute("SELECT * FROM profile ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    return {"elder_name": row["elder_name"], "pcm_name": row["pcm_name"], "physician_name": row["physician_name"]}

@app.get("/careplan")
def get_careplan():
    conn = db_conn()
    rule_engine(conn)
    row = get_or_create_today(conn)
    data = careplan_to_dict(row)
    conn.close()
    return data

@app.get("/alerts")
def get_alerts():
    conn = db_conn()
    rule_engine(conn)
    rows = conn.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 200").fetchall()
    conn.close()
    return [{
        "time": r["time"],
        "type": r["type"],
        "message": r["message"],
        "status": r["status"],
        "resolved_time": r["resolved_time"]
    } for r in rows]

@app.get("/events")
def get_events():
    conn = db_conn()
    rows = conn.execute("SELECT * FROM events ORDER BY id DESC LIMIT 120").fetchall()
    conn.close()
    return [{
        "time": r["time"],
        "event": r["event"],
        "meta": json.loads(r["meta_json"] or "{}")
    } for r in rows][::-1]

@app.post("/event")
def post_event(payload: Dict[str, Any]):
    event = (payload.get("event") or "").strip()
    meta = payload.get("meta") or {}
    if not event:
        return {"ok": False, "message": "Missing event"}

    conn = db_conn()
    get_or_create_today(conn)
    add_event(conn, event, meta)

    # ----------- Care plan updates -----------
    if event == "feeding_detected":
        update_task(conn, "breakfast", "Done")

    elif event == "medicine_given":
        update_task(conn, "medicine", "Taken")
        resolve_alert(conn, "Medicine Missed")

    elif event == "reading_done":
        update_task(conn, "reading", "Done")

    elif event == "stimulation_game_played":
        update_task(conn, "stimulation_game", "Done")

    elif event == "physio_done":
        row = get_or_create_today(conn)
        cnt = int(row["physio_count"]) + 1
        conn.execute("UPDATE careplan SET physio_count=?, physio_last=? WHERE day=?",
                     (cnt, now_str(), today_str()))
        conn.commit()

    elif event == "diaper_changed":
        update_task(conn, "diaper", "Changed")
        resolve_alert(conn, "Diaper Overdue")

    # ----------- Action required / alerts -----------
    elif event == "standing_alone_5min":
        add_alert(conn, "Fall Risk", "Elder standing unsupported for long duration (demo threshold).")

    elif event == "fall_detected":
        add_alert(conn, "Fall Detected", "Sudden posture change suggests fall. Immediate attention required.")

    elif event == "abuse_suspected":
        add_alert(conn, "Potential Abuse", "Heuristic triggered (high motion + sudden posture). Please check immediately.")

    # ----------- Posture tracking -----------
    elif event.startswith("posture_"):
        posture_name = event.replace("posture_", "").capitalize()
        conf = float(meta.get("confidence", 0.0))
        conn.execute("UPDATE careplan SET posture_status=?, posture_conf=?, posture_last=? WHERE day=?",
                     (posture_name, conf, now_str(), today_str()))
        conn.commit()

    rule_engine(conn)
    conn.close()
    return {"ok": True, "received": event}

@app.get("/reports")
def reports():
    conn = db_conn()
    rule_engine(conn)
    row = get_or_create_today(conn)

    done = 0
    total = 6
    if row["breakfast_status"] == "Done": done += 1
    if row["medicine_status"] == "Taken": done += 1
    if int(row["physio_count"]) >= 4: done += 1
    if row["reading_status"] == "Done": done += 1
    if row["stimulation_status"] == "Done": done += 1
    if row["diaper_status"] == "Changed": done += 1
    compliance = round((done / total) * 100, 2)

    alerts_active = conn.execute("SELECT COUNT(*) AS c FROM alerts WHERE status='Active'").fetchone()["c"]
    alerts_total = conn.execute("SELECT COUNT(*) AS c FROM alerts").fetchone()["c"]
    events_total = conn.execute("SELECT COUNT(*) AS c FROM events").fetchone()["c"]

    conn.close()
    return {
        "day": today_str(),
        "compliance_percent": compliance,
        "events_total": events_total,
        "alerts_active": alerts_active,
        "alerts_total": alerts_total,
        "physio_count": int(row["physio_count"]),
        "posture": row["posture_status"]
    }

@app.get("/ai/summary")
def ai_summary():
    conn = db_conn()
    rule_engine(conn)
    profile = conn.execute("SELECT * FROM profile ORDER BY id DESC LIMIT 1").fetchone()
    row = get_or_create_today(conn)
    last_events = conn.execute("SELECT event FROM events ORDER BY id DESC LIMIT 10").fetchall()
    last_events = [e["event"] for e in last_events][::-1]
    conn.close()

    summary = "\n".join([
        f"Elder: {profile['elder_name']}",
        f"Posture: {row['posture_status']} (conf: {row['posture_conf']:.2f})",
        f"Breakfast: {row['breakfast_status']}",
        f"Medicine: {row['medicine_status']}",
        f"Physio: {row['physio_count']}/4",
        f"Reading: {row['reading_status']}",
        f"Stimulation: {row['stimulation_status']}",
        f"Recent events: {', '.join(last_events) if last_events else 'None'}",
    ])
    return {"summary": summary}