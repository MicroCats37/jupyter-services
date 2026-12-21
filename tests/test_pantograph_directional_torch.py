import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("kornia")

from experiments.pantograph import DirectionalDetector, FrameIdentity, PipelineConfig


def synthetic_frame(*, clipped: bool) -> np.ndarray:
    frame = np.zeros((3, 96, 128), dtype=np.uint8)
    left, right = (0, 128) if clipped else (18, 110)
    frame[:, 58:63, left:right] = 255
    frame[:, 10:61, 62:67] = 255
    return frame


def detector() -> DirectionalDetector:
    return DirectionalDetector(
        PipelineConfig(
            candidate_step_px=2,
            candidate_group_size=32,
            line_samples=96,
            min_support_pixels=10,
            min_line_length_px=15.0,
            endpoint_margin_px=4.0,
            min_confidence=0.05,
        )
    )


@pytest.mark.parametrize("shape", [(3, 96, 128), (1, 3, 96, 128)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_worker_tensor_shapes_and_dtypes_are_supported(shape, dtype):
    array = synthetic_frame(clipped=False)
    tensor = torch.from_numpy(array)
    if len(shape) == 4:
        tensor = tensor.unsqueeze(0)
    if dtype.is_floating_point:
        tensor = tensor.float() / 255.0

    result = detector().detect(tensor, FrameIdentity("tensor", 1, "directional-v1"))

    assert result.state == "ok", result.reason
    assert result.geometry.is_valid
    assert result.geometry.a[0] < result.geometry.b[0]
    assert result.geometry.c is not None
    assert result.geometry.p is not None
    assert result.geometry.projected_p is not None
    assert result.geometry.t is not None
    assert result.lines["strip"] is not None
    assert result.lines["profile"] is not None
    assert tuple(result.views) == (
        "original",
        "gray",
        "gradient_x",
        "gradient_y",
        "strip_evidence",
        "profile_evidence",
    )
    json.dumps(result.to_dict(), allow_nan=False)


def test_strip_support_touching_roi_is_indeterminate_without_endpoints():
    result = detector().detect(
        synthetic_frame(clipped=True),
        FrameIdentity("clipped", 2, "directional-v1"),
    )

    assert result.state == "indeterminate"
    assert "ROI margin" in result.reason
    assert result.geometry.a is None
    assert result.geometry.b is None
    assert result.geometry.c is None
    assert result.geometry.projected_p is None
    assert result.geometry.t is None
    assert result.geometry.state == "indeterminado"
