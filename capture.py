import cv2
import threading
import time


class LatestFrameSource:
    def __init__(self, url: str):
        self.url = url
        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._last_frame_ts = 0.0
        self._t = threading.Thread(target=self._reader, daemon=True)
        self._t.start()

    def _reader(self):
        while True:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                self._ok = False
                time.sleep(1.0)
                continue

            self._ok = True
            consecutive_failures = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    consecutive_failures += 1
                    if consecutive_failures >= 30:
                        self._ok = False
                        break
                    time.sleep(0.01)
                    continue

                consecutive_failures = 0
                with self._lock:
                    self._frame = frame
                    self._last_frame_ts = time.time()

            cap.release()
            time.sleep(0.25)

    def get(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    @property
    def ok(self):
        return self._ok

    @property
    def last_frame_ts(self):
        return self._last_frame_ts
