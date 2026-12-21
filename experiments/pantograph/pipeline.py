"""One-frame entry point for baseline versus directional experiments."""

from __future__ import annotations

from typing import Any

from .baseline import ProductionBaselineAdapter
from .contracts import ComparisonResult, FrameIdentity, PipelineConfig
from .directional import DirectionalDetector


def compare_frame(
    frame: Any,
    *,
    frame_id: str | int,
    timestamp_ns: int = 0,
    config: PipelineConfig | None = None,
    baseline: ProductionBaselineAdapter | None = None,
) -> ComparisonResult:
    """Analyze exactly one frame without mutating production worker state."""

    resolved = config or PipelineConfig()
    identity = FrameIdentity(
        frame_id=str(frame_id),
        timestamp_ns=int(timestamp_ns),
        config_version=resolved.version,
    )
    directional = DirectionalDetector(resolved).detect(frame, identity)
    baseline_result = (baseline or ProductionBaselineAdapter()).detect(frame, identity)
    return ComparisonResult(identity, directional, baseline_result)


__all__ = ["compare_frame"]
