"""프레임 샘플링 및 비디오 파일 열거."""

from __future__ import annotations

from pathlib import Path
from typing import Generator

import cv2
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv"}


def list_video_files(directory: Path) -> list[Path]:
    return sorted(f for f in directory.iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS)


def sample_frames(video_path: Path, fps: float = 1.0) -> Generator[tuple[float, np.ndarray], None, None]:
    """비디오에서 fps 간격으로 프레임을 추출한다.

    Yields:
        (timestamp_seconds, BGR_frame)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    interval = int(round(video_fps / fps))
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % interval == 0:
                timestamp = frame_idx / video_fps
                yield timestamp, frame
            frame_idx += 1
    finally:
        cap.release()
