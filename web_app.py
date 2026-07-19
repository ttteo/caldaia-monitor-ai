import os
import time
import threading

import cv2
import requests
from flask import Flask, Response, jsonify, render_template_string

from capture import LatestFrameSource
from processors.yolo_detector import YoloDetector

# Configurazione stream
PI_IP = "192.168.1.171"
URL = f"tcp://{PI_IP}:8888"

# Webhook notifiche
WEBHOOK_URL = os.getenv("CALDAIA_WEBHOOK_URL", "")

# Soglie
DETECTION_CONFIDENCE = 0.80
SECOND_ALERT_SECONDS = 60
YELLOW_ALERT_COLOR = 0xF1C40F
SURVEILLANCE_RULES = {
    "car": {"seconds": 5, "label": "Auto"},
    "person": {"seconds": 10, "label": "Persona"},
}

app = Flask(__name__)

state = {
    "yolo_enabled": True,
    "surveillance_enabled": False,
    "notify_surveillance": True,
    "fps": 0,
    "stream_stale": True,
    "yolo_detections": [],
}

src = None
yolo = None
frame_lock = threading.Lock()
latest_frame = None
surveillance_timers = {
    cls_name: {"since": None, "notified": False, "yellow_notified": False}
    for cls_name in SURVEILLANCE_RULES
}


def is_discord_webhook(url):
    return "discord.com/api/webhooks/" in url or "discordapp.com/api/webhooks/" in url


def build_webhook_payload(message, title, extra=None, color=0xFF4444):
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    extra = extra or {}

    if is_discord_webhook(WEBHOOK_URL):
        description = message
        if extra:
            metadata = " | ".join(f"{key}: {value}" for key, value in extra.items())
            description = f"{message}\n\n{metadata}"

        return {
            "embeds": [{
                "title": title,
                "description": description,
                "color": color,
                "timestamp": timestamp,
            }]
        }

    return {
        "title": title,
        "message": message,
        "timestamp": timestamp,
        **extra,
    }


def send_webhook_notification(message, title="Caldaia Monitor", extra=None, color=0xFF4444):
    if not WEBHOOK_URL:
        return

    def _send():
        try:
            payload = build_webhook_payload(message, title, extra, color=color)
            response = requests.post(WEBHOOK_URL, json=payload, timeout=5)
            response.raise_for_status()
        except Exception as exc:
            print(f"[Webhook] Errore invio: {exc}")

    threading.Thread(target=_send, daemon=True).start()


def reset_surveillance_timers():
    for tracker in surveillance_timers.values():
        tracker["since"] = None
        tracker["notified"] = False
        tracker["yellow_notified"] = False


def update_surveillance(now_time, detected_classes):
    if not state["surveillance_enabled"]:
        reset_surveillance_timers()
        return

    for cls_name, config in SURVEILLANCE_RULES.items():
        tracker = surveillance_timers[cls_name]

        if cls_name not in detected_classes:
            tracker["since"] = None
            tracker["notified"] = False
            tracker["yellow_notified"] = False
            continue

        if tracker["since"] is None:
            tracker["since"] = now_time
            tracker["notified"] = False
            tracker["yellow_notified"] = False

        elapsed = now_time - tracker["since"]

        if (not tracker["notified"]) and elapsed >= config["seconds"] and state["notify_surveillance"]:
            tracker["notified"] = True
            send_webhook_notification(
                f"{config['label']} presente nell'inquadratura da almeno {config['seconds']} secondi",
                "Sorveglianza",
            )

        if (
            tracker["notified"]
            and (not tracker["yellow_notified"])
            and elapsed >= SECOND_ALERT_SECONDS
            and state["notify_surveillance"]
        ):
            tracker["yellow_notified"] = True
            send_webhook_notification(
                f"ALLERTA GIALLA: {config['label']} presente da oltre {SECOND_ALERT_SECONDS} secondi",
                "Sorveglianza - Allerta Gialla",
                color=YELLOW_ALERT_COLOR,
            )


def init_components():
    global src, yolo
    print("Inizializzazione componenti...")
    src = LatestFrameSource(URL)
    yolo = YoloDetector(weights="yolov8s.pt", imgsz=640, conf=0.35)
    print("Componenti pronti!")


def process_frame():
    global latest_frame
    frame_count = 0
    fps_start = time.time()

    while True:
        try:
            frame = src.get()
            if frame is None:
                state["stream_stale"] = True
                time.sleep(0.01)
                continue

            now_time = time.time()
            state["stream_stale"] = (now_time - src.last_frame_ts) > 2.0
            annotated = frame.copy()

            state["yolo_detections"] = []
            detected_surveillance_classes = set()

            if state["yolo_enabled"]:
                annotated, results = yolo.process(frame)

                if results and len(results) > 0:
                    for box in results[0].boxes:
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])
                        cls_name = results[0].names[cls_id]

                        if conf < DETECTION_CONFIDENCE:
                            continue

                        state["yolo_detections"].append({
                            "class": cls_name,
                            "confidence": round(conf, 2),
                        })

                        if cls_name in SURVEILLANCE_RULES:
                            detected_surveillance_classes.add(cls_name)

                update_surveillance(now_time, detected_surveillance_classes)
            else:
                reset_surveillance_timers()

            frame_count += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                state["fps"] = round(frame_count / elapsed, 1)
                frame_count = 0
                fps_start = time.time()

            cv2.putText(
                annotated,
                f"FPS: {state['fps']}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            if state["stream_stale"]:
                cv2.putText(
                    annotated,
                    "STREAM INSTABILE / BLOCCATO",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            with frame_lock:
                latest_frame = annotated.copy()

            time.sleep(0.01)
        except Exception as exc:
            print(f"[process_frame] Errore: {exc}")
            time.sleep(0.2)


def generate_frames():
    while True:
        with frame_lock:
            if latest_frame is None:
                time.sleep(0.01)
                continue
            frame = latest_frame.copy()

        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )
        time.sleep(0.033)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Caldaia Monitor</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: Arial, sans-serif;
            background: #1a1a2e;
            color: white;
            min-height: 100vh;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }
        h1 {
            text-align: center;
            margin-bottom: 20px;
            color: #00d4ff;
        }
        .video-container {
            width: 100%;
            background: #000;
            border-radius: 10px;
            overflow: hidden;
            margin-bottom: 20px;
        }
        .video-container img {
            width: 100%;
            display: block;
        }
        .controls {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            justify-content: center;
            margin-bottom: 20px;
        }
        .btn {
            padding: 12px 20px;
            font-size: 14px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s ease;
            font-weight: bold;
            min-width: 150px;
            color: white;
        }
        .btn:hover { transform: scale(1.03); }
        .btn-yolo { background: #4CAF50; }
        .btn-surveillance { background: #FF7043; }
        .btn-notify { background: #00b894; }
        .btn.off { background: #555; }
        .stats {
            display: flex;
            gap: 15px;
            justify-content: center;
            flex-wrap: wrap;
            margin-bottom: 20px;
        }
        .stat-box {
            background: #16213e;
            padding: 15px 25px;
            border-radius: 10px;
            text-align: center;
            min-width: 120px;
        }
        .stat-box .value {
            font-size: 28px;
            font-weight: bold;
            color: #00d4ff;
        }
        .stat-box .label {
            font-size: 12px;
            color: #888;
            margin-top: 5px;
        }
        .detections, .notify-section {
            background: #16213e;
            border-radius: 10px;
            padding: 15px;
            margin-top: 20px;
        }
        .detections h3, .notify-section h3 {
            color: #00d4ff;
            margin-bottom: 10px;
            font-size: 14px;
        }
        .detection-list {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        .detection-item {
            background: #2a2a4e;
            padding: 8px 15px;
            border-radius: 5px;
            font-size: 13px;
        }
        .detection-item .conf {
            color: #4CAF50;
            font-weight: bold;
        }
        .notify-section p {
            color: #c7c7d9;
            font-size: 13px;
            margin-bottom: 12px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Caldaia Monitor</h1>

        <div class="video-container">
            <img src="/video_feed" alt="Live Feed">
        </div>

        <div class="controls">
            <button class="btn btn-yolo" id="btnYolo" onclick="toggle('yolo')">YOLO: ON</button>
            <button class="btn btn-surveillance off" id="btnSurveillance" onclick="toggle('surveillance')">SORVEGLIANZA: OFF</button>
        </div>

        <div class="stats">
            <div class="stat-box">
                <div class="value" id="fps">--</div>
                <div class="label">Stream FPS</div>
            </div>
        </div>

        <div class="detections" id="detectionsBox" style="display:none;">
            <h3>Rilevamenti (conf > 80%)</h3>
            <div class="detection-list" id="detectionList"></div>
        </div>

        <div class="notify-section">
            <h3>Webhook</h3>
            <p>
                Sorveglianza invia il webhook solo se una auto resta visibile per almeno 5 secondi
                o una persona per almeno 10 secondi. Se restano per oltre 60 secondi continui,
                invia una seconda notifica di allerta gialla. Se spariscono prima, il timer si azzera.
            </p>
            <div class="controls" style="margin-bottom: 0;">
                <button class="btn btn-notify" id="btnNotifySurveillance" onclick="toggle('notify_surveillance')">NOTIFICHE SORVEGLIANZA: ON</button>
            </div>
        </div>
    </div>

    <script>
        let state = {
            yolo: true,
            surveillance: false,
            notifySurveillance: true
        };

        function toggle(type) {
            state[type] = !state[type];

            fetch('/toggle/' + type, { method: 'POST' });
            updateButtons();
        }

        function updateButtons() {
            document.getElementById('btnYolo').textContent = 'YOLO: ' + (state.yolo ? 'ON' : 'OFF');
            document.getElementById('btnYolo').classList.toggle('off', !state.yolo);

            document.getElementById('btnSurveillance').textContent = 'SORVEGLIANZA: ' + (state.surveillance ? 'ON' : 'OFF');
            document.getElementById('btnSurveillance').classList.toggle('off', !state.surveillance);

            document.getElementById('btnNotifySurveillance').textContent = 'NOTIFICHE SORVEGLIANZA: ' + (state.notifySurveillance ? 'ON' : 'OFF');
            document.getElementById('btnNotifySurveillance').classList.toggle('off', !state.notifySurveillance);
        }

        function updateStats() {
            fetch('/stats')
                .then(r => r.json())
                .then(data => {
                    document.getElementById('fps').textContent = data.fps;

                    const detectionsBox = document.getElementById('detectionsBox');
                    const detectionList = document.getElementById('detectionList');
                    if (data.yolo_detections && data.yolo_detections.length > 0) {
                        detectionsBox.style.display = 'block';
                        detectionList.innerHTML = data.yolo_detections.map(d =>
                            `<div class="detection-item">${d.class} <span class="conf">${(d.confidence * 100).toFixed(0)}%</span></div>`
                        ).join('');
                    } else {
                        detectionsBox.style.display = 'none';
                    }

                    state.yolo = data.yolo_enabled;
                    state.surveillance = data.surveillance_enabled;
                    state.notifySurveillance = data.notify_surveillance;
                    updateButtons();
                });
        }

        setInterval(updateStats, 1000);
        updateStats();
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/toggle/<component>", methods=["POST"])
def toggle(component):
    if component == "yolo":
        state["yolo_enabled"] = not state["yolo_enabled"]
        if not state["yolo_enabled"]:
            reset_surveillance_timers()
    elif component == "surveillance":
        state["surveillance_enabled"] = not state["surveillance_enabled"]
        reset_surveillance_timers()
        print(f"Sorveglianza: {'ON' if state['surveillance_enabled'] else 'OFF'}")
    elif component == "notify_surveillance":
        state["notify_surveillance"] = not state["notify_surveillance"]
        print(f"Notifiche sorveglianza: {'ON' if state['notify_surveillance'] else 'OFF'}")
    elif component == "notify_yolo":
        # Alias legacy
        state["notify_surveillance"] = not state["notify_surveillance"]
        print(f"Notifiche sorveglianza: {'ON' if state['notify_surveillance'] else 'OFF'}")

    return jsonify(success=True)


@app.route("/stats")
def stats():
    return jsonify({
        "fps": state["fps"],
        "stream_stale": state["stream_stale"],
        "yolo_enabled": state["yolo_enabled"],
        "surveillance_enabled": state["surveillance_enabled"],
        "notify_surveillance": state["notify_surveillance"],
        "yolo_detections": state["yolo_detections"],
    })


if __name__ == "__main__":
    init_components()

    print("In attesa del primo frame...")
    while src.get() is None:
        time.sleep(0.1)
    print("Stream connesso!")

    processing_thread = threading.Thread(target=process_frame, daemon=True)
    processing_thread.start()

    print("\n" + "=" * 50)
    print("Apri nel browser: http://localhost:5000")
    print("=" * 50 + "\n")

    app.run(host="0.0.0.0", port=5000, threaded=True)
