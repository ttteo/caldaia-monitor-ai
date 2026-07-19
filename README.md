# Caldaia Monitor

Real-time object detection and surveillance system for a remote camera feed. The application ingests a raw video stream from a Raspberry Pi over TCP, runs YOLOv8 inference on each frame, and serves an annotated live feed through a web interface with configurable alerting.

## Overview

The system is built around three decoupled stages:

1. **Capture** - a background thread continuously reads the network stream and keeps only the most recent frame in memory.
2. **Inference** - YOLOv8 detects objects on the latest available frame and produces an annotated image.
3. **Delivery** - a Flask server streams the annotated frames to the browser as MJPEG and exposes a JSON endpoint for statistics.

Detection events are evaluated against time-based surveillance rules that trigger webhook notifications.

## Architecture

### Frame acquisition

`capture.py` implements `LatestFrameSource`, a threaded reader using OpenCV with the FFmpeg backend. It follows a latest-frame-wins strategy: the reader thread overwrites a single shared frame buffer under a lock rather than filling a queue. Consumers therefore always process the newest frame available, which prevents the latency accumulation typical of buffered network streams at the cost of dropping intermediate frames.

The reader is self-healing. After thirty consecutive failed reads it releases the capture handle and reopens the stream, so transient network interruptions or a restart of the sender do not require restarting the application.

### Detection

`processors/yolo_detector.py` wraps the Ultralytics YOLOv8 model. The execution device is selected at runtime: on a CUDA-capable machine the model runs in FP16 with cuDNN autotuning enabled, otherwise it falls back to CPU in full precision. The detector returns both the annotated frame and the raw results, allowing the caller to apply its own filtering logic.

### Web application

`web_app.py` is the main entry point. A dedicated worker thread runs the capture and inference loop independently of request handling, writing annotated frames to a shared buffer. HTTP clients receive the video through a `multipart/x-mixed-replace` response, an MJPEG stream that renders in a plain `img` element without any client-side video library. A polling script updates frame rate and detection data from a JSON endpoint once per second.

The interface exposes runtime toggles for inference, surveillance mode, and notifications.

### Surveillance logic

Raw per-frame detections are unsuitable for alerting because a single spurious inference would fire a notification. The system applies two filters:

- A confidence threshold of 0.80, stricter than the 0.35 threshold used for drawing bounding boxes.
- A persistence timer per object class. An alert is only sent once a class has been continuously present for a minimum duration (five seconds for vehicles, ten seconds for people). If the class disappears from the frame, the timer resets.

If an object remains visible for more than sixty seconds after the initial alert, a second escalated notification is sent. Notifications are dispatched from a separate thread so that network latency on the webhook endpoint never stalls the video pipeline.

Webhook payloads are formatted according to the destination: Discord endpoints receive a structured embed with severity colouring, while any other endpoint receives a generic JSON object.

## Requirements

- Python 3.10 or later
- A video source reachable over TCP (see configuration below)
- Optional: a CUDA-capable GPU for higher throughput

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

For CPU-only execution, install the CPU build of PyTorch to avoid pulling in the CUDA runtime:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

On a machine with a CUDA-capable GPU, install PyTorch following the instructions at pytorch.org for the appropriate CUDA version, then install the remaining requirements.

Note that `ultralytics` depends on `opencv-python-headless`, which does not provide GUI functions. The requirements file pins `opencv-python` explicitly because the desktop entry points rely on `cv2.imshow`.

Model weights are downloaded automatically by Ultralytics on first run and are not tracked in this repository.

## Configuration

The stream endpoint is defined at the top of `web_app.py`:

```python
PI_IP = "192.168.1.171"
URL = f"tcp://{PI_IP}:8888"
```

The notification endpoint is read from the environment and notifications are silently disabled when it is unset:

```bash
export CALDAIA_WEBHOOK_URL="https://discord.com/api/webhooks/..."
```

Detection thresholds and surveillance rules are defined as module-level constants in `web_app.py`.

## Usage

Start the web application:

```bash
python web_app.py
```

The interface is available at `http://localhost:5000`. The server binds to all interfaces, making it reachable from other devices on the local network.

A desktop client is also available for local debugging, rendering the annotated stream in an OpenCV window with keyboard controls:

```bash
python main.py
```

## Project structure

```
capture.py                     Threaded network stream reader
main.py                        Desktop client with OpenCV window
web_app.py                     Flask server, surveillance logic, web interface
processors/yolo_detector.py    YOLOv8 inference wrapper
yolo_stream.py                 Standalone prototype
```

## Technologies

Python, OpenCV, FFmpeg, PyTorch, Ultralytics YOLOv8, Flask, MJPEG streaming.
