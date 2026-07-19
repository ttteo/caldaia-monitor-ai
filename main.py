import time
import cv2
from capture import LatestFrameSource
from processors.yolo_detector import YoloDetector

PI_IP = "192.168.1.171"
URL = f"tcp://{PI_IP}:8888"

def main():
    # Stato controlli
    yolo_enabled = True
    
    # FPS counter
    fps = 0
    frame_count = 0
    fps_start = time.time()

    src = LatestFrameSource(URL)
    yolo = YoloDetector(weights="yolov8n.pt", imgsz=640, conf=0.35)

    # Attendi il primo frame
    print("In attesa del primo frame...")
    while src.get() is None:
        time.sleep(0.1)
    print("Stream connesso!")
    print("\n" + "="*50)
    print("CONTROLLI TASTIERA:")
    print("  Y = Toggle YOLO on/off")
    print("  Q = Esci")
    print("="*50 + "\n")

    while True:
        frame = src.get()
        if frame is None:
            time.sleep(0.01)
            continue

        annotated = frame.copy()

        # YOLO
        if yolo_enabled:
            annotated, _ = yolo.process(frame)

        # Calcola FPS
        frame_count += 1
        elapsed = time.time() - fps_start
        if elapsed >= 1.0:
            fps = round(frame_count / elapsed, 1)
            frame_count = 0
            fps_start = time.time()

        # Disegna info sul frame
        info_y = 30
        cv2.putText(annotated, f"FPS: {fps}", (10, info_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        info_y += 30
        cv2.putText(annotated, f"YOLO: {'ON' if yolo_enabled else 'OFF'} (Y)", (10, info_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if yolo_enabled else (0, 0, 255), 2)

        cv2.imshow("Caldaia Monitor", annotated)
        
        # Gestione tasti
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("y"):
            yolo_enabled = not yolo_enabled
            print(f"YOLO: {'ON' if yolo_enabled else 'OFF'}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
