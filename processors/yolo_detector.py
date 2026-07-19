import torch
from ultralytics import YOLO


class YoloDetector:
    def __init__(self, weights="yolov8s.pt", imgsz=640, conf=0.35):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.half = self.device == "cuda"  # FP16 solo su GPU
        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True
        self.model = YOLO(weights)
        self.model.to(self.device)
        self.imgsz = imgsz
        self.conf = conf
        print(f"[YOLO] Device: {self.device} | FP16: {self.half}")

    def process(self, frame):
        results = self.model(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            verbose=False,
            device=self.device,
            half=self.half,
        )
        annotated = results[0].plot()
        return annotated, results
