"""Flask control, telemetry, and YOLOv8 vision server for the Raspberry Pi Centipede Robot.

Exposes the HTTP API consumed by the Flutter client (`centipede_control_app`):
  - GET /             : Connection / health check
  - GET /set_cmd      : Robot movement command (`forward`, `backward`, `left`, `right`, `stop`)
  - GET /get_sensors  : Segment telemetry (`seg2`, `seg3`, `seg4`)
  - GET /video        : Single JPEG frame (YOLOv8-annotated when enabled)
  - GET /capture      : Capture frame, include detection summary, and forward to Telegram
  - GET /detections   : Latest YOLOv8 detections JSON
"""

from __future__ import annotations

import atexit
import os
import threading
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from pi_controller import VALID_COMMANDS, PiController
from yolo_detector import YoloDetector

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

load_dotenv()

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "5000"))
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# Minimal valid 1x1 JPEG used as a fallback when no camera is attached in mock mode.
PLACEHOLDER_JPEG = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00"
    b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
    b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
    b"\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342"
    b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4"
    b"\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b"
    b"\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xfb\xd2\x8a(\x03\xff\xd9"
)

app = Flask(__name__)
CORS(app)

pi = PiController()
detector = YoloDetector()
atexit.register(pi.cleanup)

_camera_lock = threading.Lock()
_camera = None


def _get_camera():
    """Lazily initialize an OpenCV VideoCapture instance if cv2 is available."""
    global _camera
    if cv2 is None:
        return None
    if _camera is None or not _camera.isOpened():
        _camera = cv2.VideoCapture(CAMERA_INDEX)
    return _camera


def capture_jpeg_frame() -> tuple[bytes | None, list[dict]]:
    """Capture a camera frame, run YOLOv8 annotation if enabled, and return JPEG bytes."""
    with _camera_lock:
        cam = _get_camera()
        if cam is not None and cam.isOpened():
            ok, frame = cam.read()
            if ok:
                jpeg_bytes, detections = detector.process_frame(frame)
                if jpeg_bytes is not None:
                    return jpeg_bytes, detections

    if pi.mode == "mock":
        return PLACEHOLDER_JPEG, []
    return None, []


def send_photo_to_telegram(image_bytes: bytes, caption: str) -> tuple[bool, str]:
    """Send captured JPEG bytes to Telegram if bot credentials are configured."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False, "Telegram credentials not configured"

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    files = {"photo": ("capture.jpg", image_bytes, "image/jpeg")}
    data = {"chat_id": TELEGRAM_CHAT_ID, "caption": caption}
    response = requests.post(url, data=data, files=files, timeout=10)
    if response.ok:
        return True, "Photo sent to Telegram"
    return False, f"Telegram API error ({response.status_code}): {response.text}"


@app.get("/")
def health_check():
    """Health check endpoint polled by the Flutter app on connect."""
    return (
        jsonify(
            {
                "status": "ok",
                "robot": "centipede",
                "hardware_mode": pi.mode,
                "yolo_enabled": detector.enabled,
                "current_command": pi.current_command,
            }
        ),
        200,
    )


@app.get("/set_cmd")
def set_command():
    """Handle movement commands from the control pad (`?cmd=forward|backward|left|right|stop`)."""
    cmd = (request.args.get("cmd") or "").strip().lower()
    if cmd not in VALID_COMMANDS:
        return (
            jsonify({"error": f"Invalid command '{cmd}'", "valid": sorted(VALID_COMMANDS)}),
            400,
        )

    applied = pi.send_command(cmd)
    return jsonify({"status": "ok", "cmd": applied}), 200


@app.get("/get_sensors")
def get_sensors():
    """Return latest segment sensor readings (`seg2`, `seg3`, `seg4`)."""
    return jsonify(pi.read_sensors()), 200


@app.get("/video")
def video_frame():
    """Return one JPEG image frame (polled every 500 ms by `VideoStreamWidget`)."""
    frame, _ = capture_jpeg_frame()
    if frame is None:
        return jsonify({"error": "Camera unavailable"}), 503
    return Response(frame, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/detections")
def get_detections():
    """Return the latest YOLOv8 detections from the most recent video/capture frame."""
    return (
        jsonify(
            {
                "yolo_enabled": detector.enabled,
                "detections": detector.latest_detections,
            }
        ),
        200,
    )


@app.get("/capture")
def capture_photo():
    """Capture a photo, save a local copy, and upload it to Telegram when configured."""
    frame, detections = capture_jpeg_frame()
    if frame is None:
        return jsonify({"error": "Camera unavailable"}), 503

    captures_dir = Path(__file__).resolve().parent / "captures"
    captures_dir.mkdir(exist_ok=True)
    filename = f"capture_{int(time.time())}.jpg"
    file_path = captures_dir / filename
    file_path.write_bytes(frame)

    labels = sorted({d["label"] for d in detections}) if detections else []
    caption = f"Centipede Robot Capture ({filename})"
    if labels:
        caption += f" | Detected: {', '.join(labels)}"

    sent, telegram_msg = send_photo_to_telegram(frame, caption=caption)
    return (
        jsonify(
            {
                "status": "ok",
                "saved_file": file_path.name,
                "detections": detections,
                "telegram_sent": sent,
                "message": telegram_msg,
            }
        ),
        200,
    )


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, threaded=True)
