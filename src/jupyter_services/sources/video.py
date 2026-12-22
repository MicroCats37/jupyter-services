"""Indexed local video decoding without buffering the complete clip."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import importlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np


def _ffprobe_metadata(path: Path) -> tuple[int, float, int, int] | None:
    executable = shutil.which("ffprobe")
    if executable is None:
        return None

    completed = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,nb_frames,width,height,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        return None

    try:
        payload = json.loads(completed.stdout)
        stream = payload["streams"][0]
        fps = float(Fraction(stream["avg_frame_rate"]))
        duration = float(stream.get("duration") or payload["format"]["duration"])
        raw_count = stream.get("nb_frames")
        frame_count = int(raw_count) if raw_count not in (None, "N/A") else round(duration * fps)
        width = int(stream["width"])
        height = int(stream["height"])
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None

    if frame_count <= 0 or not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        return None
    return frame_count, fps, width, height


@dataclass(frozen=True)
class VideoInfo:
    """Stable metadata reported by a local video file."""

    path: str
    frame_count: int
    fps: float
    width: int
    height: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["duration_seconds"] = self.duration_seconds
        return payload


@dataclass(frozen=True)
class VideoFrame:
    """One decoded RGB uint8 frame in CHW layout."""

    image: np.ndarray
    index: int
    timestamp_ns: int
    time_seconds: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "index": self.index,
            "timestamp_ns": self.timestamp_ns,
            "time_seconds": self.time_seconds,
        }


class LocalVideoSource:
    """Read a local file sequentially or by zero-based frame index.

    The decoder retains only its normal internal buffers. Moving backward or to
    a non-adjacent frame seeks the capture; sequential playback keeps decoding
    forward from the current position.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        if not self.path.is_file():
            raise FileNotFoundError(f"video file does not exist: {self.path}")

        try:
            self._cv2 = importlib.import_module("cv2")
        except ImportError as exc:
            raise RuntimeError(
                "local video playback requires OpenCV (cv2); install the video extra"
            ) from exc

        self._capture = self._cv2.VideoCapture(str(self.path))
        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(f"OpenCV could not open video: {self.path}")

        try:
            metadata = _ffprobe_metadata(self.path)
            if metadata is None:
                metadata = (
                    int(self._capture.get(self._cv2.CAP_PROP_FRAME_COUNT)),
                    float(self._capture.get(self._cv2.CAP_PROP_FPS)),
                    int(self._capture.get(self._cv2.CAP_PROP_FRAME_WIDTH)),
                    int(self._capture.get(self._cv2.CAP_PROP_FRAME_HEIGHT)),
                )
            frame_count, fps, width, height = metadata
            if frame_count <= 0 or width <= 0 or height <= 0:
                raise RuntimeError("video has incomplete frame metadata")
            if not math.isfinite(fps) or fps <= 0.0:
                raise RuntimeError("video has invalid frame rate metadata")
        except Exception:
            self._capture.release()
            raise

        self.info = VideoInfo(
            path=str(self.path),
            frame_count=frame_count,
            fps=fps,
            width=width,
            height=height,
        )
        self._next_index = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def seek(self, index: int) -> int:
        """Position the next read at ``index`` and return the validated index."""

        self._ensure_open()
        target = self._validate_index(index)
        if not self._capture.set(self._cv2.CAP_PROP_POS_FRAMES, target):
            raise RuntimeError(f"OpenCV could not seek to frame {target}")
        self._next_index = target
        return target

    def rewind(self) -> None:
        self.seek(0)

    def read(self, index: int | None = None) -> VideoFrame:
        """Decode the next frame, or seek and decode an explicit frame index."""

        self._ensure_open()
        target = self._next_index if index is None else self._validate_index(index)
        if target >= self.info.frame_count:
            raise EOFError("end of video")
        if target != self._next_index:
            self.seek(target)

        ok, bgr = self._capture.read()
        if not ok or bgr is None:
            raise RuntimeError(f"OpenCV could not decode frame {target}")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise RuntimeError(f"decoded frame {target} is not a three-channel image")

        image = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
        time_seconds = target / self.info.fps
        self._next_index = target + 1
        return VideoFrame(
            image=image,
            index=target,
            timestamp_ns=round(time_seconds * 1_000_000_000),
            time_seconds=time_seconds,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._capture.release()
        self._closed = True

    def __enter__(self) -> "LocalVideoSource":
        self._ensure_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("video source is closed")

    def _validate_index(self, index: int) -> int:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("frame index must be an integer")
        if not 0 <= index < self.info.frame_count:
            raise IndexError(
                f"frame index {index} is outside 0..{self.info.frame_count - 1}"
            )
        return index


__all__ = ["LocalVideoSource", "VideoFrame", "VideoInfo"]
