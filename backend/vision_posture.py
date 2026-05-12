import time, math
import cv2
import requests
import mediapipe as mp
from collections import deque

BACKEND_EVENT_URL = "http://127.0.0.1:8000/event"
VISION_FRAME_URL = "http://127.0.0.1:8000/vision_frame"

# Webcam only (ONLY this file opens webcam)
CAM_SOURCE = 0

# -----------------------------
# Demo thresholds / cooldowns
# -----------------------------
POSTURE_SEND_COOLDOWN = 1.5
STANDING_SECONDS_FOR_ALERT = 25
FALL_COOLDOWN = 12

# Eating (Breakfast)
EATING_DISTANCE_THRESHOLD = 0.08
EATING_GESTURE_COUNT = 6
EATING_TIME_WINDOW = 30
BREAKFAST_COOLDOWN = 120  # seconds

# Medicine gesture MVP
MED_HAND_TO_MOUTH_THRESHOLD = 0.07
MED_COOLDOWN = 120

# Physio (arm raises)
PHYSIO_TARGET_REPS_FOR_1_SESSION = 10
PHYSIO_SESSION_COOLDOWN = 15

# Reading: sitting + stillness
READING_STILLNESS_SECONDS = 20
STILLNESS_THRESHOLD = 0.006
READING_COOLDOWN = 180

# Stimulation: sitting + frequent hand activity
STIM_SECONDS_WINDOW = 20
STIM_HIT_THRESHOLD = 12
HAND_MOTION_THRESHOLD = 0.015
STIM_COOLDOWN = 180

# Abuse heuristic
ABUSE_MOTION_SPIKE = 0.03
ABUSE_COOLDOWN = 30

# Show local window? (you can set False if you want only dashboard)
SHOW_LOCAL_WINDOW = True

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

def send_event(event_name, meta=None):
    try:
        requests.post(BACKEND_EVENT_URL, json={"event": event_name, "meta": meta or {}}, timeout=1.5)
    except Exception:
        pass

def upload_frame_to_backend(frame_bgr):
    try:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        requests.post(VISION_FRAME_URL, data=buf.tobytes(), timeout=0.5)
    except Exception:
        pass

def dist(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2)

def avg_motion(prev_lm, lm):
    if prev_lm is None:
        return 0.0
    s = 0.0
    n = 0
    for i in range(len(lm)):
        s += abs(lm[i].x - prev_lm[i].x) + abs(lm[i].y - prev_lm[i].y)
        n += 2
    return s / max(1, n)

def classify_posture(lm):
    ls = lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    rs = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    lh = lm[mp_pose.PoseLandmark.LEFT_HIP.value]
    rh = lm[mp_pose.PoseLandmark.RIGHT_HIP.value]
    lk = lm[mp_pose.PoseLandmark.LEFT_KNEE.value]
    rk = lm[mp_pose.PoseLandmark.RIGHT_KNEE.value]

    shoulder_y = (ls.y + rs.y)/2
    hip_y = (lh.y + rh.y)/2
    knee_y = (lk.y + rk.y)/2

    vis = sum([x.visibility for x in lm]) / len(lm)
    conf = round(max(0.0, min(1.0, vis)), 2)

    if abs(shoulder_y - hip_y) < 0.08:
        return "lying", conf
    if abs(knee_y - hip_y) < 0.12:
        return "sitting", conf
    return "standing", conf

def main():
    cap = cv2.VideoCapture(CAM_SOURCE, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ Webcam not opened. Close Camera app/Zoom/Meet or allow permissions.")
        return

    last_posture = None
    last_posture_send = 0.0
    standing_start = None

    # Eating
    hand_mouth_hits = deque()
    last_breakfast_ts = 0.0

    # Medicine
    last_med_ts = 0.0

    # Physio
    physio_state = "DOWN"
    physio_reps = 0
    last_physio_ts = 0.0

    # Reading
    still_start = None
    last_reading_ts = 0.0

    # Stimulation
    stim_hits = deque()
    last_stim_ts = 0.0

    # Fall / Abuse
    prev_lm = None
    last_motion = 0.0
    last_fall_ts = 0.0
    last_abuse_ts = 0.0

    print("✅ Vision running. Posting events to:", BACKEND_EVENT_URL)
    print("✅ Streaming AI output to dashboard at /vision_feed")

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        now = time.time()

        posture, conf = "unknown", 0.0
        motion = 0.0

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            motion = avg_motion(prev_lm, lm)
            prev_lm = [x for x in lm]

            posture, conf = classify_posture(lm)

            # POSTURE event
            if posture != last_posture and (now - last_posture_send) > POSTURE_SEND_COOLDOWN:
                send_event(f"posture_{posture}", {"confidence": conf, "source": "vision"})
                last_posture = posture
                last_posture_send = now

            # FALL RISK (standing too long)
            if posture == "standing":
                if standing_start is None:
                    standing_start = now
                if (now - standing_start) >= STANDING_SECONDS_FOR_ALERT:
                    send_event("standing_alone_5min", {"standing_seconds": int(now - standing_start), "source": "vision"})
                    standing_start = now
            else:
                standing_start = None

            # FALL + ABUSE heuristic
            if posture == "lying" and (now - last_fall_ts) > FALL_COOLDOWN:
                if last_motion > ABUSE_MOTION_SPIKE:
                    if (now - last_abuse_ts) > ABUSE_COOLDOWN:
                        send_event("abuse_suspected", {"motion": last_motion, "source": "vision"})
                        last_abuse_ts = now
                else:
                    send_event("fall_detected", {"source": "vision"})
                last_fall_ts = now

            # EATING (breakfast)
            if posture == "sitting" and (now - last_breakfast_ts) > BREAKFAST_COOLDOWN:
                nose = lm[mp_pose.PoseLandmark.NOSE.value]
                lw = lm[mp_pose.PoseLandmark.LEFT_WRIST.value]
                rw = lm[mp_pose.PoseLandmark.RIGHT_WRIST.value]

                if dist(lw, nose) < EATING_DISTANCE_THRESHOLD or dist(rw, nose) < EATING_DISTANCE_THRESHOLD:
                    hand_mouth_hits.append(now)

                while hand_mouth_hits and (now - hand_mouth_hits[0]) > EATING_TIME_WINDOW:
                    hand_mouth_hits.popleft()

                if len(hand_mouth_hits) >= EATING_GESTURE_COUNT:
                    send_event("feeding_detected", {"method": "hand_to_mouth", "source": "vision"})
                    last_breakfast_ts = now
                    hand_mouth_hits.clear()
            else:
                if posture != "sitting":
                    hand_mouth_hits.clear()

            # MEDICINE gesture (standing + hand-to-mouth)
            if posture == "standing" and (now - last_med_ts) > MED_COOLDOWN:
                nose = lm[mp_pose.PoseLandmark.NOSE.value]
                lw = lm[mp_pose.PoseLandmark.LEFT_WRIST.value]
                rw = lm[mp_pose.PoseLandmark.RIGHT_WRIST.value]
                if dist(lw, nose) < MED_HAND_TO_MOUTH_THRESHOLD or dist(rw, nose) < MED_HAND_TO_MOUTH_THRESHOLD:
                    send_event("medicine_given", {"method": "gesture", "source": "vision"})
                    last_med_ts = now

            # PHYSIO (arm raises)
            if posture == "standing":
                ls = lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                rs = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
                lw = lm[mp_pose.PoseLandmark.LEFT_WRIST.value]
                rw = lm[mp_pose.PoseLandmark.RIGHT_WRIST.value]

                shoulder_y = (ls.y + rs.y) / 2
                wrist_y = (lw.y + rw.y) / 2

                wrists_up = wrist_y < (shoulder_y - 0.05)
                wrists_down = wrist_y > (shoulder_y + 0.02)

                if physio_state == "DOWN" and wrists_up:
                    physio_state = "UP"
                elif physio_state == "UP" and wrists_down:
                    physio_state = "DOWN"
                    physio_reps += 1

                if physio_reps >= PHYSIO_TARGET_REPS_FOR_1_SESSION and (now - last_physio_ts) > PHYSIO_SESSION_COOLDOWN:
                    send_event("physio_done", {"reps": physio_reps, "exercise": "arm_raises", "source": "vision"})
                    last_physio_ts = now
                    physio_reps = 0
            else:
                physio_state = "DOWN"

            # READING (sitting + stillness)
            if posture == "sitting" and (now - last_reading_ts) > READING_COOLDOWN:
                if motion < STILLNESS_THRESHOLD:
                    if still_start is None:
                        still_start = now
                    if (now - still_start) >= READING_STILLNESS_SECONDS:
                        send_event("reading_done", {"method": "stillness", "seconds": READING_STILLNESS_SECONDS, "source": "vision"})
                        last_reading_ts = now
                        still_start = None
                else:
                    still_start = None
            else:
                still_start = None

            # STIMULATION (sitting + frequent activity)
            if posture == "sitting" and (now - last_stim_ts) > STIM_COOLDOWN:
                if motion > HAND_MOTION_THRESHOLD:
                    stim_hits.append(now)

                while stim_hits and (now - stim_hits[0]) > STIM_SECONDS_WINDOW:
                    stim_hits.popleft()

                if len(stim_hits) >= STIM_HIT_THRESHOLD:
                    send_event("stimulation_game_played", {"method": "hand_activity", "source": "vision"})
                    last_stim_ts = now
                    stim_hits.clear()
            else:
                if posture != "sitting":
                    stim_hits.clear()

            last_motion = motion

        # overlay for demo
        cv2.putText(frame, f"Posture: {posture} conf:{conf:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(frame, f"Motion: {motion:.4f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, f"Physio reps: {physio_reps}/{PHYSIO_TARGET_REPS_FOR_1_SESSION}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        # send to backend for dashboard display
        upload_frame_to_backend(frame)

        # optional local preview
        if SHOW_LOCAL_WINDOW:
            cv2.imshow("Citraverse Vision (local preview)", frame)
            if cv2.waitKey(1) & 0xFF in [ord("q"), ord("Q")]:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()