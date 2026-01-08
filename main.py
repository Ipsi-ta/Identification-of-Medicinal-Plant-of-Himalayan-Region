"""
=====================================================
YOLOv8 LIVE PLANT CLASSIFICATION (AUTO MODE)
-----------------------------------------------------
Features:
✔ Live camera feed using OpenCV
✔ YOLOv8 classification model for plant identification
✔ Automatic image capture if confidence > 90%
✔ Delay between captures to avoid duplicates
✔ Excel logging with Date, Time, GPS & Map link
=====================================================
"""

# ===================== IMPORT REQUIRED LIBRARIES =====================

import cv2
import time
import os
import numpy as np
import pandas as pd
import geocoder
from datetime import datetime
from ultralytics import YOLO

# ===================== CONFIGURATION =====================

MODEL_PATH = r"C:\Users\ipsit\OneDrive\Documents\Final yr p\best.pt"

CONF_THRESHOLD = 0.90     # 90% confidence
CAPTURE_DELAY = 3         # seconds
IMG_SIZE = 224

SAVE_DIR = "captured_images"
EXCEL_FILE = "plant_detection_log.xlsx"

os.makedirs(SAVE_DIR, exist_ok=True)

# ===================== LOAD YOLOv8 MODEL =====================

print("🔄 Loading YOLOv8 model...")
model = YOLO(MODEL_PATH)
print("✅ Model loaded successfully")

# ===================== EXCEL INITIALIZATION =====================

if not os.path.exists(EXCEL_FILE):
    df = pd.DataFrame(columns=[
        "Image Name",
        "Date",
        "Time",
        "Plant Name",
        "Confidence (%)",
        "Latitude",
        "Longitude",
        "GPS Location Link"
    ])
    df.to_excel(EXCEL_FILE, index=False)

# ===================== GPS FUNCTION =====================

def get_gps_location():
    """
    Fetch approximate GPS location using IP address.
    """
    try:
        g = geocoder.ip("me")
        if g.ok and g.latlng:
            return g.latlng[0], g.latlng[1]
    except:
        pass
    return None, None

# ===================== CAMERA INITIALIZATION =====================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()

print("🔴 Live detection started — Press 'Q' to quit")

last_capture_time = 0

# ===================== LIVE LOOP =====================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

    # YOLOv8 classification
    results = model.predict(
        source=img,
        imgsz=IMG_SIZE,
        verbose=False
    )

    probs = results[0].probs
    cls_id = probs.top1
    confidence = probs.top1conf.item()
    label = model.names[cls_id]

    # ===================== DISPLAY =====================

    h, w, _ = frame.shape
    cv2.rectangle(frame, (20, 20), (w - 20, h - 20), (0, 255, 0), 2)

    text = f"{label} ({confidence * 100:.2f}%)"
    cv2.putText(
        frame,
        text,
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # ===================== AUTO CAPTURE =====================

    current_time = time.time()

    if confidence >= CONF_THRESHOLD and (current_time - last_capture_time) >= CAPTURE_DELAY:

        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")

        image_name = f"{label}_{now.strftime('%Y%m%d_%H%M%S')}.jpg"
        image_path = os.path.join(SAVE_DIR, image_name)

        cv2.imwrite(image_path, frame)

        lat, lon = get_gps_location()

        if lat is not None and lon is not None:
            gps_link = f"https://www.google.com/maps?q={lat},{lon}"
        else:
            gps_link = "Location unavailable"

        df = pd.read_excel(EXCEL_FILE)
        df.loc[len(df)] = [
            image_name,
            date_str,
            time_str,
            label,
            round(confidence * 100, 2),
            lat,
            lon,
            gps_link
        ]
        df.to_excel(EXCEL_FILE, index=False)

        print(f"📸 Saved: {image_name} | {confidence * 100:.2f}%")

        last_capture_time = current_time

    # ===================== SHOW WINDOW =====================

    cv2.imshow("YOLOv8 Live Plant Classification", frame)

    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

# ===================== CLEANUP =====================

cap.release()
cv2.destroyAllWindows()
print("✅ Live detection stopped")
