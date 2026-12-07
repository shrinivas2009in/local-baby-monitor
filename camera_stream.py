"""
Module 1: camera_stream.py
RTSP / local video / USB webcam frame capture & base64 JPEG encoding.
"""

import base64
import os
import time
from pathlib import Path

import cv2

_video_cap = None
_video_pos_frame = 0
_video_start_time = 0.0

RTSP_URL = os.getenv("RTSP_URL", "demo_crib.mp4")
SAMPLE_IMAGE = "sample.jpg"


def reset_video_clock() -> None:
    global _video_cap, _video_pos_frame, _video_start_time
    if _video_cap is not None:
        _video_cap.release()
        _video_cap = None
    _video_pos_frame = 0
    _video_start_time = time.time()


def _resize_keep_aspect(frame, max_width: int = 640):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    new_h = int(round(h * (max_width / w)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def grab_frame_bytes(rtsp_url: str | int) -> bytes | None:
    global _video_cap, _video_pos_frame, _video_start_time

    source_str = str(rtsp_url).strip()

    # Resolve relative video files next to camera_stream.py
    video_path = Path(source_str)
    if not video_path.is_absolute():
        candidate = Path(__file__).resolve().parent / video_path
        if candidate.exists():
            video_path = candidate

    if video_path.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv") and video_path.exists():
        if _video_cap is None or not _video_cap.isOpened():
            _video_cap = cv2.VideoCapture(str(video_path))
            _video_pos_frame = 0
            _video_start_time = time.time()

        fps = _video_cap.get(cv2.CAP_PROP_FPS) or 10.0
        total_frames = int(_video_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1200)
        target_frame = int((time.time() - _video_start_time) * fps) % max(total_frames, 1)

        if target_frame < _video_pos_frame:
            _video_cap.release()
            _video_cap = cv2.VideoCapture(str(video_path))
            _video_pos_frame = 0

        while _video_pos_frame < target_frame:
            if not _video_cap.grab():
                break
            _video_pos_frame += 1

        ok, frame = _video_cap.read()
        _video_pos_frame += 1
        if not ok or frame is None:
            return None

        frame = _resize_keep_aspect(frame, 640)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return buf.tobytes() if ok else None

    # Handle USB webcams ("0", "1") or live RTSP streams
    if source_str.isdigit():
        cam_idx = int(source_str)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(cam_idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        cap = cv2.VideoCapture(source_str)

    if not cap.isOpened():
        cap.release()
        return None

    frame = None
    for _ in range(4):
        ok, frame = cap.read()
        if not ok:
            frame = None

    cap.release()
    if frame is None:
        return None

    frame = _resize_keep_aspect(frame, 640)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else None


def bytes_to_base64_url(jpeg_bytes: bytes) -> str:
    base64_encoded = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{base64_encoded}"