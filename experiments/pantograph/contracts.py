"""Stable, JSON-serializable contracts for one experimental frame."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .geometry import Centrality

PIPELINE_SCHEMA_VERSION = "pantograph.pipeline.v1"
VIEW_NAMES = (
    "original",
    "gray",
    "gradient_x",
    "gradient_y",
    "strip_evidence",
    "profile_evidence",
)

PipelineState = Literal["ok", "indeterminate", "unavailable"]


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for a single, stateless directional analysis."""

    version: str = "directional-v1"
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    blur_kernel: int = 5
    blur_sigma: float = 1.2
    strip_angle_degrees: tuple[float, float, float] = (-8.0, 8.0, 2.0)
    profile_angle_degrees: tuple[float, float, float] = (-12.0, 12.0, 3.0)
    strip_y_fraction: tuple[float, float] = (0.25, 0.85)
    profile_x_fraction: tuple[float, float] = (0.08, 0.92)
    candidate_step_px: int = 2
    candidate_group_size: int = 128
    line_samples: int = 128
    evidence_quantile: float = 0.82
    orientation_ratio: float = 1.15
    support_band_px: float = 3.0
    endpoint_margin_px: float = 4.0
    min_support_pixels: int = 20
    min_line_length_px: float = 20.0
    min_confidence: float = 0.12
    span_cm: float = 120.0
    central_span_cm: float = 80.0

    def __post_init__(self) -> None:
        x, y, width, height = self.roi
        if min(x, y, width, height) < 0.0 or x + width > 1.0 or y + height > 1.0:
            raise ValueError("roi must be a normalized rectangle inside the frame")
        if width <= 0.0 or height <= 0.0:
            raise ValueError("roi width and height must be positive")
        if self.blur_kernel < 3 or self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be an odd integer greater than one")
        if self.blur_sigma <= 0.0:
            raise ValueError("blur_sigma must be positive")
        if self.candidate_step_px <= 0 or self.candidate_group_size <= 0:
            raise ValueError("candidate steps and groups must be positive")
        if self.line_samples < 8 or self.min_support_pixels < 2:
            raise ValueError("line_samples and min_support_pixels are too small")
        if not 0.0 < self.evidence_quantile < 1.0:
            raise ValueError("evidence_quantile must be inside (0, 1)")
        for name, angles in (
            ("strip_angle_degrees", self.strip_angle_degrees),
            ("profile_angle_degrees", self.profile_angle_degrees),
        ):
            if angles[0] > angles[1] or angles[2] <= 0.0:
                raise ValueError(f"{name} must be (minimum, maximum, positive step)")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["roi"] = list(self.roi)
        payload["strip_angle_degrees"] = list(self.strip_angle_degrees)
        payload["profile_angle_degrees"] = list(self.profile_angle_degrees)
        payload["strip_y_fraction"] = list(self.strip_y_fraction)
        payload["profile_x_fraction"] = list(self.profile_x_fraction)
        return payload


@dataclass(frozen=True)
class FrameIdentity:
    frame_id: str
    timestamp_ns: int
    config_version: str
    schema_version: str = PIPELINE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DirectionalResult:
    identity: FrameIdentity
    state: PipelineState
    confidence: float
    reason: str | None
    views: dict[str, Any]
    geometry: Centrality
    lines: dict[str, list[list[float]] | None] = field(default_factory=dict)
    diagnostics: dict[str, float | int] = field(default_factory=dict)
    stage_latency_ms: dict[str, float] = field(default_factory=dict)
    roi_xyxy: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        missing = set(VIEW_NAMES) - self.views.keys()
        if missing:
            raise ValueError(f"missing named views: {sorted(missing)}")

    @property
    def metrics(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "confidence": float(self.confidence),
            "reason": self.reason,
            "stage_latency_ms": {
                name: round(float(value), 3)
                for name, value in self.stage_latency_ms.items()
            },
            "diagnostics": dict(self.diagnostics),
            "electrical_contact_confirmed": False,
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            **self.identity.to_dict(),
            "roi_xyxy": list(self.roi_xyxy) if self.roi_xyxy else None,
            "view_names": list(VIEW_NAMES),
            "geometry": self.geometry.to_dict(),
            "metrics": self.metrics,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity.to_dict(),
            "state": self.state,
            "confidence": float(self.confidence),
            "reason": self.reason,
            "view_names": list(VIEW_NAMES),
            "view_shapes": {
                name: list(value.shape) if value is not None else None
                for name, value in self.views.items()
            },
            "geometry": self.geometry.to_dict(),
            "lines": self.lines,
            "diagnostics": dict(self.diagnostics),
            "roi_xyxy": list(self.roi_xyxy) if self.roi_xyxy else None,
            "metrics": self.metrics,
        }


@dataclass(frozen=True)
class BaselineResult:
    identity: FrameIdentity
    state: PipelineState
    confidence: float
    reason: str | None
    detector: str = "kornia-contact-strip"
    latency_ms: float = 0.0
    lines: tuple[dict[str, float], ...] = ()
    contact_candidate: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity.to_dict(),
            "state": self.state,
            "confidence": float(self.confidence),
            "reason": self.reason,
            "detector": self.detector,
            "latency_ms": round(float(self.latency_ms), 3),
            "lines": list(self.lines),
            "contact_candidate": (
                list(self.contact_candidate) if self.contact_candidate else None
            ),
            "electrical_contact_confirmed": False,
        }


@dataclass(frozen=True)
class ComparisonResult:
    identity: FrameIdentity
    directional: DirectionalResult
    baseline: BaselineResult

    def __post_init__(self) -> None:
        if self.directional.identity != self.identity or self.baseline.identity != self.identity:
            raise ValueError("comparison inputs must describe the same frame and config")

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity.to_dict(),
            "directional": self.directional.to_dict(),
            "baseline": self.baseline.to_dict(),
            "comparison": {
                "directional_state": self.directional.state,
                "directional_confidence": float(self.directional.confidence),
                "baseline_state": self.baseline.state,
                "baseline_confidence": float(self.baseline.confidence),
                "latency_ms": {
                    "directional": round(
                        float(self.directional.stage_latency_ms.get("total", 0.0)), 3
                    ),
                    "baseline": round(float(self.baseline.latency_ms), 3),
                },
            },
        }


def empty_views(original: Any = None) -> dict[str, Any]:
    return {name: original if name == "original" else None for name in VIEW_NAMES}


__all__ = [
    "BaselineResult",
    "ComparisonResult",
    "DirectionalResult",
    "FrameIdentity",
    "PIPELINE_SCHEMA_VERSION",
    "PipelineConfig",
    "PipelineState",
    "VIEW_NAMES",
    "empty_views",
]
