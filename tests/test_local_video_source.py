import json
from types import SimpleNamespace

import numpy as np
import pytest

from jupyter_services import LocalVideoSource
from jupyter_services.sources.video import _ffprobe_metadata


class FakeCapture:
    def __init__(self, frames, *, opened=True, fps=2.0):
        self.frames = frames
        self.opened = opened
        self.fps = fps
        self.position = 0
        self.seek_calls = []
        self.release_calls = 0

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return {
            1: len(self.frames),
            2: self.fps,
            3: self.frames[0].shape[1],
            4: self.frames[0].shape[0],
        }[prop]

    def set(self, prop, value):
        assert prop == 5
        self.position = int(value)
        self.seek_calls.append(self.position)
        return True

    def read(self):
        if self.position >= len(self.frames):
            return False, None
        frame = self.frames[self.position].copy()
        self.position += 1
        return True, frame

    def release(self):
        self.release_calls += 1


def fake_cv2(capture):
    return SimpleNamespace(
        CAP_PROP_FRAME_COUNT=1,
        CAP_PROP_FPS=2,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_POS_FRAMES=5,
        VideoCapture=lambda _path: capture,
    )


def open_source(tmp_path, monkeypatch, capture):
    path = tmp_path / "clip.mp4"
    path.touch()
    monkeypatch.setattr(
        "jupyter_services.sources.video.importlib.import_module",
        lambda name: fake_cv2(capture) if name == "cv2" else None,
    )
    return LocalVideoSource(path)


def test_reads_rgb_chw_frames_sequentially_without_seeking(tmp_path, monkeypatch):
    first = np.zeros((2, 3, 3), dtype=np.uint8)
    first[0, 0] = [10, 20, 30]
    capture = FakeCapture([first, np.full_like(first, 8)], fps=2.0)
    source = open_source(tmp_path, monkeypatch, capture)

    frame = source.read()
    second = source.read()

    assert frame.image.shape == (3, 2, 3)
    assert frame.image[:, 0, 0].tolist() == [30, 20, 10]
    assert frame.to_dict() == {"index": 0, "timestamp_ns": 0, "time_seconds": 0.0}
    assert second.index == 1
    assert second.timestamp_ns == 500_000_000
    assert capture.seek_calls == []
    assert source.info.to_dict()["duration_seconds"] == 1.0


def test_explicit_frame_reads_are_repeatable_and_seek_only_when_needed(
    tmp_path, monkeypatch
):
    frames = [np.full((2, 2, 3), value, dtype=np.uint8) for value in range(3)]
    capture = FakeCapture(frames)
    source = open_source(tmp_path, monkeypatch, capture)

    first = source.read(2)
    repeated = source.read(2)
    source.rewind()
    replayed = source.read()

    assert np.array_equal(first.image, repeated.image)
    assert repeated.index == 2
    assert replayed.index == 0
    assert capture.seek_calls == [2, 2, 0]


def test_validates_indexes_and_releases_capture_once(tmp_path, monkeypatch):
    capture = FakeCapture([np.zeros((2, 2, 3), dtype=np.uint8)])
    source = open_source(tmp_path, monkeypatch, capture)

    with pytest.raises(IndexError, match="outside"):
        source.read(1)
    with pytest.raises(TypeError, match="integer"):
        source.read(0.5)

    source.close()
    source.close()
    assert capture.release_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        source.read()


def test_ffprobe_metadata_uses_average_rate_for_variable_frame_rate(
    tmp_path, monkeypatch
):
    path = tmp_path / "variable-rate.mp4"
    path.touch()
    payload = {
        "streams": [
            {
                "avg_frame_rate": "4770000/453673",
                "nb_frames": "N/A",
                "width": 1920,
                "height": 1080,
                "duration": "5.040800",
            }
        ],
        "format": {"duration": "5.040800"},
    }
    monkeypatch.setattr(
        "jupyter_services.sources.video.shutil.which", lambda _name: "ffprobe"
    )
    monkeypatch.setattr(
        "jupyter_services.sources.video.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout=json.dumps(payload)
        ),
    )

    frame_count, fps, width, height = _ffprobe_metadata(path)

    assert frame_count == 53
    assert fps == pytest.approx(10.514181)
    assert (width, height) == (1920, 1080)
