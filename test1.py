"""
=====================================================
YOLOv8 LIVE PLANT CLASSIFICATION (AUTO MODE)
=====================================================
✔ IP Camera feed (OpenCV)
✔ YOLOv8 classification model
✔ Label + confidence overlay
✔ Auto image capture if confidence > threshold
✔ Time buffer between captures
✔ Excel logging with timestamp + GPS
✔ Stable for Python 3.10 + CPU PyTorch
=====================================================
"""

# ===================== IMPORTS =====================
import cv2
import time
import os
import pandas as pd
import geocoder
from datetime import datetime
from ultralytics import YOLO

# ===================== CONFIG =====================
MODEL_PATH = r"C:\Users\ipsit\OneDrive\Documents\Final yr p\best.pt"

IP_CAMERA_URL = "http://10.100.103.236:4747/video"

CONF_THRESHOLD = 0.90      # 90% confidence
CAPTURE_DELAY = 3          # seconds between captures

SAVE_DIR = "captured_images"
EXCEL_FILE = "plant_detection_log.xlsx"

os.makedirs(SAVE_DIR, exist_ok=True)

# ===================== LOAD YOLO MODEL =====================
print("🔄 Loading YOLOv8 classification model...")
model = YOLO(MODEL_PATH)
print("✅ Model loaded successfully")

# ===================== EXCEL SETUP =====================
if not os.path.exists(EXCEL_FILE):
    df = pd.DataFrame(columns=[
        "Image Name",
        "Timestamp",
        "Plant Name",
        "Confidence (%)",
        "Latitude",
        "Longitude"
    ])
    df.to_excel(EXCEL_FILE, index=False)

# ===================== GPS FUNCTION =====================
def get_gps_location():
    """
    Fetch approximate GPS using IP
    """
    try:
        g = geocoder.ip("me")
        if g.ok and g.latlng:
            return g.latlng[0], g.latlng[1]
    except Exception:
        pass
    return None, None

# ===================== CAMERA SETUP =====================
cap = cv2.VideoCapture(IP_CAMERA_URL)

if not cap.isOpened():
    print("❌ ERROR: IP Camera not accessible")
    exit()

print("🔴 Live classification started — Press 'Q' to quit")

last_capture_time = 0

# ===================== LIVE LOOP =====================
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ ERROR: Failed to read frame")
        break

    # ===================== YOLO CLASSIFICATION =====================
    results = model.predict(
        source=frame,
        verbose=False
    )

    # Safety check
    if not results or results[0].probs is None:
        cv2.imshow("YOLOv8 Live Plant Classification", frame)
        if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
            break
        continue

    probs = results[0].probs
    cls_id = int(probs.top1)
    confidence = float(probs.top1conf)
    label = model.names[cls_id]

    # ===================== DISPLAY =====================
    display_text = f"{label} : {confidence*100:.2f}%"
    color = (0, 255, 0) if confidence >= CONF_THRESHOLD else (0, 255, 255)

    cv2.putText(
        frame,
        display_text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2,
        cv2.LINE_AA
    )

    # ===================== AUTO SAVE LOGIC =====================
    current_time = time.time()

    if confidence >= CONF_THRESHOLD and (current_time - last_capture_time) >= CAPTURE_DELAY:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_name = f"{label}_{timestamp}.jpg"
        image_path = os.path.join(SAVE_DIR, image_name)

        cv2.imwrite(image_path, frame)

        lat, lon = get_gps_location()

        df = pd.read_excel(EXCEL_FILE)
        df.loc[len(df)] = [
            image_name,
            timestamp,
            label,
            round(confidence * 100, 2),
            lat,
            lon
        ]
        df.to_excel(EXCEL_FILE, index=False)

        print(f"📸 Captured: {image_name} | {confidence*100:.2f}%")

        last_capture_time = current_time

    # ===================== SHOW WINDOW =====================
    cv2.imshow("YOLOv8 Live Plant Classification", frame)

    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

# ===================== CLEANUP =====================
cap.release()
cv2.destroyAllWindows()
print("✅ Live detection stopped")