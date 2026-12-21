"""Experimental pantograph pipeline; no backend is imported at package load."""

from .baseline import ProductionBaselineAdapter
from .contracts import (
    BaselineResult,
    ComparisonResult,
    DirectionalResult,
    FrameIdentity,
    PipelineConfig,
    VIEW_NAMES,
)
from .directional import DirectionalDetector
from .geometry import Centrality, project
from .pipeline import compare_frame

__all__ = [
    "BaselineResult",
    "Centrality",
    "ComparisonResult",
    "DirectionalDetector",
    "DirectionalResult",
    "FrameIdentity",
    "PipelineConfig",
    "ProductionBaselineAdapter",
    "VIEW_NAMES",
    "compare_frame",
    "project",
]
