import time
import requests

BASE = "http://127.0.0.1:8000"

def send(event):
    r = requests.post(f"{BASE}/event", json={"elder_id": 1, "event": event})
    print(event, r.status_code, r.json())

if __name__ == "__main__":
    print("Simulating Citraverse events...")
    send("feeding_detected")
    time.sleep(1)
    send("medicine_given")
    time.sleep(1)
    send("physio_done")
    time.sleep(1)
    send("physio_done")
    time.sleep(1)
    send("diaper_changed")
    print("Done ✅")
