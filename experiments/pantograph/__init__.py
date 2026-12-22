"""Experimental pantograph pipeline; no backend is imported at package load."""

from .baseline import ProductionBaselineAdapter
from .config import MultiProfileConfig
from .contracts import (
    BaselineResult,
    ComparisonResult,
    DirectionalResult,
    FrameIdentity,
    PipelineConfig,
    VIEW_NAMES,
)
from .directional import DirectionalDetector
from .diagnostics import MULTIPROFILE_VIEW_NAMES
from .geometry import Centrality, project
from .head_tracker import HeadState
from .measurement import ProfileMeasurement, classify_offset_cm, intersect_profile
from .pipeline import (
    FrameMeta,
    MultiProfilePipeline,
    MultiProfileResult,
    VariantOutput,
    VariantRunner,
    compare_frame,
)

__all__ = [
    "BaselineResult",
    "Centrality",
    "ComparisonResult",
    "DirectionalDetector",
    "DirectionalResult",
    "FrameIdentity",
    "FrameMeta",
    "HeadState",
    "MULTIPROFILE_VIEW_NAMES",
    "MultiProfileConfig",
    "MultiProfilePipeline",
    "MultiProfileResult",
    "PipelineConfig",
    "ProductionBaselineAdapter",
    "ProfileMeasurement",
    "VariantOutput",
    "VariantRunner",
    "VIEW_NAMES",
    "compare_frame",
    "classify_offset_cm",
    "intersect_profile",
    "project",
]
