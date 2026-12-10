"""YOLOv8 (ultralytics) object detection wrapper for the Centipede camera stream."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:
    YOLO = None


class YoloDetector:
    """Runs YOLOv8 `.pt` inference on camera frames and draws bounding boxes."""

    def __init__(
        self,
        enabled: bool | None = None,
        model_path: str | None = None,
        confidence: float | None = None,
    ) -> None:
        if enabled is None:
            enabled = os.getenv("YOLO_ENABLED", "true").lower() == "true"
        self.enabled = enabled
        self.confidence = (
            confidence
            if confidence is not None
            else float(os.getenv("YOLO_CONFIDENCE", "0.45"))
        )

        raw_model_path = model_path or os.getenv("YOLO_MODEL_PATH", "models/yolov8n.pt")
        path_obj = Path(raw_model_path)
        if not path_obj.is_absolute():
            path_obj = Path(__file__).resolve().parent / path_obj
        self.model_path = path_obj

        self._lock = threading.Lock()
        self._model = None
        self._latest_detections: list[dict[str, Any]] = []

        if self.enabled:
            self._load_model()

    def _load_model(self) -> None:
        if YOLO is None:
            logger.warning(
                "ultralytics is not installed; disabling YOLO inference."
            )
            self.enabled = False
            return

        try:
            # If the local .pt file exists, load it directly; otherwise ultralytics
            # can auto-download standard weights like yolov8n.pt into its target path.
            target = str(self.model_path) if self.model_path.exists() else self.model_path.name
            self._model = YOLO(target)
            logger.info("Loaded YOLOv8 model: %s", target)
        except Exception as exc:
            logger.warning("Failed to load YOLO model (%s); disabling YOLO.", exc)
            self.enabled = False

    @property
    def latest_detections(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._latest_detections)

    def process_frame(self, frame_bgr: Any) -> tuple[bytes | None, list[dict[str, Any]]]:
        """Run optional YOLOv8 inference on a BGR OpenCV frame and return JPEG bytes + detections."""
        if cv2 is None or frame_bgr is None:
            return None, []

        detections: list[dict[str, Any]] = []
        output_frame = frame_bgr

        if self.enabled and self._model is not None:
            results = self._model.predict(
                source=frame_bgr,
                conf=self.confidence,
                verbose=False,
            )
            if results:
                res = results[0]
                output_frame = res.plot()
                names = res.names or {}
                if res.boxes is not None:
                    for box in res.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                        detections.append(
                            {
                                "label": names.get(cls_id, str(cls_id)),
                                "confidence": round(conf, 3),
                                "bbox": xyxy,
                            }
                        )

        with self._lock:
            self._latest_detections = detections

        ok, buffer = cv2.imencode(".jpg", output_frame)
        if not ok:
            return None, detections
        return buffer.tobytes(), detections
