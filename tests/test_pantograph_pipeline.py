import json

import numpy as np
import pytest

from experiments.pantograph import (
    BaselineResult,
    ComparisonResult,
    DirectionalResult,
    FrameIdentity,
    PipelineConfig,
    ProductionBaselineAdapter,
    VIEW_NAMES,
    compare_frame,
    project,
)
from experiments.pantograph.contracts import empty_views


def test_missing_production_baseline_is_explicit(monkeypatch):
    def missing(_name):
        raise ModuleNotFoundError("gopro_control is not on PYTHONPATH")

    monkeypatch.setattr("experiments.pantograph.baseline.importlib.import_module", missing)
    identity = FrameIdentity("frame-7", 42, "directional-v1")

    result = ProductionBaselineAdapter().detect(
        np.zeros((3, 24, 32), dtype=np.uint8), identity
    )

    assert result.state == "unavailable"
    assert result.confidence == 0.0
    assert "gopro_control is not on PYTHONPATH" in result.reason
    assert result.identity == identity


def test_one_frame_contract_has_named_views_and_serializable_metrics():
    frame = np.zeros((3, 24, 32), dtype=np.uint8)
    result = compare_frame(frame, frame_id="sample-1", timestamp_ns=123)

    assert result.identity == result.directional.identity == result.baseline.identity
    assert tuple(result.directional.views) == VIEW_NAMES
    assert result.directional.views["original"] is frame
    payload = result.to_dict()
    assert payload["identity"]["frame_id"] == "sample-1"
    assert payload["identity"]["config_version"] == "directional-v1"
    assert payload["directional"]["metrics"]["electrical_contact_confirmed"] is False
    json.dumps(payload, allow_nan=False)


def test_comparison_rejects_results_from_different_frames():
    first = FrameIdentity("first", 1, "v1")
    second = FrameIdentity("second", 2, "v1")
    directional = DirectionalResult(
        identity=first,
        state="indeterminate",
        confidence=0.0,
        reason="test",
        views=empty_views(),
        geometry=project(None, None, None),
    )
    baseline = BaselineResult(
        identity=second,
        state="unavailable",
        confidence=0.0,
        reason="test",
    )

    with pytest.raises(ValueError, match="same frame and config"):
        ComparisonResult(first, directional, baseline)


def test_pipeline_config_rejects_invalid_roi_and_candidate_groups():
    with pytest.raises(ValueError, match="normalized rectangle"):
        PipelineConfig(roi=(0.8, 0.0, 0.4, 1.0))
    with pytest.raises(ValueError, match="groups"):
        PipelineConfig(candidate_group_size=0)
