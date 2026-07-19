import cv2, time, threading, torch
from ultralytics import YOLO

PI_IP = "192.168.1.171"
url = f"tcp://{PI_IP}:8888"

latest = {"frame": None}
lock = threading.Lock()

def reader():
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Non riesco ad aprire lo stream: {url}")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        with lock:
            latest["frame"] = frame

t = threading.Thread(target=reader, daemon=True)
t.start()

device = "cuda" if torch.cuda.is_available() else "cpu"
use_half = device == "cuda"
model = YOLO("yolov8n.pt")
model.to(device)
if use_half:
    model.model.half()
print(f"[YOLO] Device: {device} | FP16: {use_half}")

while True:
    with lock:
        frame = None if latest["frame"] is None else latest["frame"].copy()
    if frame is None:
        time.sleep(0.01)
        continue

    results = model(frame, imgsz=640, conf=0.35, verbose=False, device=device, half=use_half)
    annotated = results[0].plot()

    cv2.imshow("YOLO stream", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
