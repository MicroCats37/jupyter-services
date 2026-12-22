"""Validated configuration for the stateful multiprofile experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


Variant = Literal["V2", "V3"]


@dataclass(frozen=True)
class MultiProfileConfig:
    """Parameters with explicit pixel, degree, millisecond, and cm units."""

    version: str = "multiprofile-v3.0"
    variant: Variant = "V3"
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    mirrored: bool = False
    head_y_fraction: tuple[float, float] = (0.20, 0.90)
    head_angle_degrees: tuple[float, float, float] = (-8.0, 8.0, 2.0)
    candidate_step_px: int = 2
    max_horizontal_candidates: int = 8
    candidate_dedup_y_px: float = 5.0
    candidate_dedup_angle_degrees: float = 3.0
    min_head_length_px: float = 80.0
    min_bar_gap_px: float = 8.0
    max_bar_gap_px: float = 80.0
    max_pair_angle_delta_degrees: float = 4.0
    gap_columns: int = 8
    min_visible_gap_columns: int = 6
    min_gap_score: float = 0.08
    min_head_score: float = 0.18
    min_candidate_margin: float = 0.035
    acquire_confirmation_ms: float = 20.0
    recovery_confirmation_ms: float = 35.0
    uncertain_timeout_ms: float = 50.0
    lost_timeout_ms: float = 150.0
    gaussian_center_sigma_px: float = 45.0
    gaussian_width_sigma_px: float = 80.0
    gaussian_angle_sigma_degrees: float = 6.0
    gaussian_prior_weight: float = 0.20
    profile_angle_degrees: tuple[float, float] = (-18.0, 18.0)
    min_profile_height_px: float = 25.0
    min_profile_width_px: float = 3.0
    max_profile_width_px: float = 24.0
    profile_edge_merge_px: float = 2.0
    profile_score_quantile: float = 0.80
    max_profile_candidates: int = 12
    profile_association_distance_px: float = 35.0
    profile_ambiguity_px: float = 3.0
    profile_max_missed_ms: float = 100.0
    profile_confirmation_hits: int = 1
    physical_span_cm: float | None = None
    central_span_cm: float = 80.0
    min_crossing_sine: float = 0.10

    def __post_init__(self) -> None:
        x, y, width, height = self.roi
        if min(x, y, width, height) < 0.0 or x + width > 1.0 or y + height > 1.0:
            raise ValueError("roi must be a normalized rectangle inside the frame")
        if width <= 0.0 or height <= 0.0:
            raise ValueError("roi width and height must be positive")
        if self.variant not in ("V2", "V3"):
            raise ValueError("variant must be V2 or V3")
        if not 0.0 <= self.head_y_fraction[0] < self.head_y_fraction[1] <= 1.0:
            raise ValueError("head_y_fraction must be increasing inside [0, 1]")
        if self.head_angle_degrees[0] > self.head_angle_degrees[1] or self.head_angle_degrees[2] <= 0:
            raise ValueError("head_angle_degrees must contain min, max, positive step")
        if self.candidate_step_px <= 0 or self.max_horizontal_candidates < 2:
            raise ValueError("candidate step and count must be positive")
        if not 2 <= self.gap_columns <= 32:
            raise ValueError("gap_columns must be between 2 and 32")
        if not 1 <= self.min_visible_gap_columns <= self.gap_columns:
            raise ValueError("min_visible_gap_columns must not exceed gap_columns")
        if not 0 < self.min_bar_gap_px < self.max_bar_gap_px:
            raise ValueError("bar gap limits must be positive and increasing")
        if self.min_head_length_px <= 0 or not 0.0 <= self.min_head_score <= 1.0:
            raise ValueError("head length and score thresholds are invalid")
        if min(
            self.acquire_confirmation_ms,
            self.recovery_confirmation_ms,
            self.uncertain_timeout_ms,
            self.lost_timeout_ms,
        ) < 0:
            raise ValueError("tracking intervals must be non-negative milliseconds")
        if min(
            self.gaussian_center_sigma_px,
            self.gaussian_width_sigma_px,
            self.gaussian_angle_sigma_degrees,
        ) <= 0:
            raise ValueError("Gaussian prior sigmas must be positive")
        if not 0.0 <= self.gaussian_prior_weight < 1.0:
            raise ValueError("gaussian_prior_weight must be inside [0, 1)")
        if not 0.0 < self.min_profile_width_px < self.max_profile_width_px:
            raise ValueError("profile width limits must be positive and increasing")
        if not 0.0 < self.profile_score_quantile < 1.0:
            raise ValueError("profile_score_quantile must be inside (0, 1)")
        if self.profile_confirmation_hits < 1:
            raise ValueError("profile_confirmation_hits must be positive")
        if self.physical_span_cm is not None and self.physical_span_cm <= 0:
            raise ValueError("physical_span_cm must be positive or None")
        if self.central_span_cm <= 0:
            raise ValueError("central_span_cm must be positive")
        if self.physical_span_cm is not None and self.central_span_cm > self.physical_span_cm:
            raise ValueError("central_span_cm must not exceed physical_span_cm")
        if not 0.0 < self.min_crossing_sine < 1.0:
            raise ValueError("min_crossing_sine must be inside (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for name in (
            "roi",
            "head_y_fraction",
            "head_angle_degrees",
            "profile_angle_degrees",
        ):
            payload[name] = list(payload[name])
        return payload


__all__ = ["MultiProfileConfig", "Variant"]
