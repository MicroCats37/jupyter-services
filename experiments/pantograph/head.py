"""Horizontal candidates, paired bars, robust gap scoring, and deduplication."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from .config import MultiProfileConfig
from .features import SharedFeatures, to_numpy

Point = tuple[float, float]
Line = tuple[Point, Point]


@dataclass(frozen=True)
class HorizontalCandidate:
    line: Line
    center_y: float
    angle_degrees: float
    score: float
    support_fraction: float
    length_px: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": [list(point) for point in self.line],
            "center_y": self.center_y,
            "angle_degrees": self.angle_degrees,
            "score": self.score,
            "support_fraction": self.support_fraction,
            "length_px": self.length_px,
        }


@dataclass(frozen=True)
class GapScore:
    score: float
    coverage: float
    visible_columns: int
    column_scores: tuple[float | None, ...]
    top_scores: tuple[float, ...]
    bottom_scores: tuple[float, ...]
    interior_scores: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "coverage": self.coverage,
            "visible_columns": self.visible_columns,
            "column_scores": list(self.column_scores),
            "top_scores": list(self.top_scores),
            "bottom_scores": list(self.bottom_scores),
            "interior_scores": list(self.interior_scores),
        }


@dataclass(frozen=True)
class HeadCandidate:
    upper: HorizontalCandidate
    lower: HorizontalCandidate
    a: Point
    b: Point
    center: Point
    width_px: float
    angle_degrees: float
    bar_gap_px: float
    gap: GapScore
    geometry_score: float
    observed_left: bool
    observed_right: bool
    temporal_prior: float = 1.0
    combined_score: float | None = None

    @property
    def score(self) -> float:
        return self.geometry_score if self.combined_score is None else self.combined_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "upper": self.upper.to_dict(),
            "lower": self.lower.to_dict(),
            "A": list(self.a),
            "B": list(self.b),
            "center": list(self.center),
            "width_px": self.width_px,
            "angle_degrees": self.angle_degrees,
            "bar_gap_px": self.bar_gap_px,
            "gap": self.gap.to_dict(),
            "geometry_score": self.geometry_score,
            "temporal_prior": self.temporal_prior,
            "score": self.score,
            "observed_left": self.observed_left,
            "observed_right": self.observed_right,
        }


def _line_samples(evidence: np.ndarray, center_y: float, angle_degrees: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = evidence.shape
    x = np.arange(width, dtype=np.float32)
    y = center_y + math.tan(math.radians(angle_degrees)) * (x - (width - 1) / 2.0)
    yi = np.rint(y).astype(np.int32)
    valid = (yi >= 0) & (yi < height)
    values = np.zeros(width, dtype=np.float32)
    values[valid] = evidence[yi[valid], np.arange(width)[valid]]
    return x, y, values


def horizontal_candidates(features: SharedFeatures, config: MultiProfileConfig) -> list[HorizontalCandidate]:
    evidence = to_numpy(features.horizontal).astype(np.float32, copy=False)
    height, width = evidence.shape
    positive = evidence[evidence > np.finfo(np.float32).eps]
    if positive.size == 0:
        return []
    reference = max(float(np.quantile(positive, 0.95)), 1e-8)
    support_threshold = max(float(np.quantile(positive, 0.65)), reference * 0.20)
    y_start = max(1, int(height * config.head_y_fraction[0]))
    y_stop = min(height - 1, int(height * config.head_y_fraction[1]))
    angles = np.arange(
        config.head_angle_degrees[0],
        config.head_angle_degrees[1] + config.head_angle_degrees[2] * 0.5,
        config.head_angle_degrees[2],
    )
    raw: list[HorizontalCandidate] = []
    for angle in angles:
        for center_y in range(y_start, y_stop + 1, config.candidate_step_px):
            x, y, values = _line_samples(evidence, center_y, float(angle))
            support = values >= support_threshold
            if not support.any():
                continue
            indices = np.flatnonzero(support)
            groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
            segment = max(groups, key=len)
            left, right = int(segment[0]), int(segment[-1])
            length = float(math.hypot(right - left, y[right] - y[left]))
            if length < config.min_head_length_px:
                continue
            strength = min(1.0, float(values[segment].mean()) / reference)
            support_fraction = len(segment) / width
            raw.append(
                HorizontalCandidate(
                    line=((float(x[left]), float(y[left])), (float(x[right]), float(y[right]))),
                    center_y=float(center_y),
                    angle_degrees=float(angle),
                    score=strength * support_fraction,
                    support_fraction=support_fraction,
                    length_px=length,
                )
            )
    raw.sort(key=lambda item: item.score, reverse=True)
    kept: list[HorizontalCandidate] = []
    for candidate in raw:
        duplicate = any(
            abs(candidate.center_y - other.center_y) <= config.candidate_dedup_y_px
            and abs(candidate.angle_degrees - other.angle_degrees)
            <= config.candidate_dedup_angle_degrees
            for other in kept
        )
        if not duplicate:
            kept.append(candidate)
        if len(kept) >= config.max_horizontal_candidates:
            break
    return kept


def score_gap_columns(
    evidence: np.ndarray,
    upper: HorizontalCandidate,
    lower: HorizontalCandidate,
    *,
    columns: int = 8,
) -> GapScore:
    """Score paired bars while treating high-response interior columns as occluded."""

    evidence = np.asarray(evidence, dtype=np.float32)
    height, width = evidence.shape
    left = max(0, int(math.ceil(max(upper.line[0][0], lower.line[0][0]))))
    right = min(width - 1, int(math.floor(min(upper.line[1][0], lower.line[1][0]))))
    if right - left + 1 < columns:
        return GapScore(0.0, 0.0, 0, tuple([None] * columns), tuple([0.0] * columns), tuple([0.0] * columns), tuple([0.0] * columns))
    edges = np.linspace(left, right + 1, columns + 1, dtype=np.int32)
    frame_reference = max(float(np.quantile(evidence, 0.95)), 1e-8)
    top_values: list[float] = []
    bottom_values: list[float] = []
    interior_values: list[float] = []
    column_scores: list[float | None] = []
    for index in range(columns):
        xs = np.arange(edges[index], max(edges[index] + 1, edges[index + 1]))
        top_samples: list[float] = []
        bottom_samples: list[float] = []
        interior_samples: list[float] = []
        for x in xs:
            top_y = int(round(upper.center_y + math.tan(math.radians(upper.angle_degrees)) * (x - (width - 1) / 2.0)))
            bottom_y = int(round(lower.center_y + math.tan(math.radians(lower.angle_degrees)) * (x - (width - 1) / 2.0)))
            if not (0 <= top_y < bottom_y < height):
                continue
            top_values_at_x = evidence[max(0, top_y - 1) : min(height, top_y + 2), x]
            bottom_values_at_x = evidence[max(0, bottom_y - 1) : min(height, bottom_y + 2), x]
            top_samples.append(float(top_values_at_x.max(initial=0.0)))
            bottom_samples.append(float(bottom_values_at_x.max(initial=0.0)))
            if bottom_y - top_y > 3:
                interior_samples.append(float(evidence[top_y + 2 : bottom_y - 1, x].mean()))
        top = float(np.mean(top_samples)) if top_samples else 0.0
        bottom = float(np.mean(bottom_samples)) if bottom_samples else 0.0
        interior = float(np.mean(interior_samples)) if interior_samples else 0.0
        top_values.append(top)
        bottom_values.append(bottom)
        interior_values.append(interior)
        paired_signal = min(top, bottom)
        occluded = interior > max(frame_reference * 0.30, paired_signal * 0.90)
        if occluded:
            column_scores.append(None)
        else:
            column_scores.append(max(0.0, (paired_signal - interior) / frame_reference))
    visible = [value for value in column_scores if value is not None]
    coverage = len(visible) / columns
    score = float(np.median(visible)) * coverage if visible else 0.0
    return GapScore(
        score=min(1.0, score),
        coverage=coverage,
        visible_columns=len(visible),
        column_scores=tuple(column_scores),
        top_scores=tuple(top_values),
        bottom_scores=tuple(bottom_values),
        interior_scores=tuple(interior_values),
    )


def paired_head_candidates(
    features: SharedFeatures,
    candidates: list[HorizontalCandidate],
    config: MultiProfileConfig,
) -> list[HeadCandidate]:
    evidence = to_numpy(features.horizontal)
    x0, y0, _, _ = features.roi_xyxy
    pairs: list[HeadCandidate] = []

    def source_candidate(candidate: HorizontalCandidate) -> HorizontalCandidate:
        return replace(
            candidate,
            line=tuple((point[0] + x0, point[1] + y0) for point in candidate.line),  # type: ignore[arg-type]
            center_y=candidate.center_y + y0,
        )

    for upper in candidates:
        for lower in candidates:
            gap_px = lower.center_y - upper.center_y
            if not config.min_bar_gap_px <= gap_px <= config.max_bar_gap_px:
                continue
            if abs(upper.angle_degrees - lower.angle_degrees) > config.max_pair_angle_delta_degrees:
                continue
            gap = score_gap_columns(evidence, upper, lower, columns=config.gap_columns)
            if gap.visible_columns < config.min_visible_gap_columns or gap.score < config.min_gap_score:
                continue
            left = max(upper.line[0][0], lower.line[0][0])
            right = min(upper.line[1][0], lower.line[1][0])
            width_px = right - left
            if width_px < config.min_head_length_px:
                continue
            angle = (upper.angle_degrees + lower.angle_degrees) / 2.0
            center_y = (upper.center_y + lower.center_y) / 2.0
            slope = math.tan(math.radians(angle))
            local_a = (left, center_y + slope * (left - (evidence.shape[1] - 1) / 2.0))
            local_b = (right, center_y + slope * (right - (evidence.shape[1] - 1) / 2.0))
            bar_score = min(upper.score, lower.score)
            geometry_score = min(1.0, 0.55 * bar_score + 0.45 * gap.score)
            margin = max(2.0, config.candidate_dedup_y_px)
            pairs.append(
                HeadCandidate(
                    upper=source_candidate(upper),
                    lower=source_candidate(lower),
                    a=(local_a[0] + x0, local_a[1] + y0),
                    b=(local_b[0] + x0, local_b[1] + y0),
                    center=((local_a[0] + local_b[0]) / 2.0 + x0, (local_a[1] + local_b[1]) / 2.0 + y0),
                    width_px=width_px,
                    angle_degrees=angle,
                    bar_gap_px=gap_px,
                    gap=gap,
                    geometry_score=geometry_score,
                    observed_left=left > margin,
                    observed_right=right < evidence.shape[1] - 1 - margin,
                )
            )
    pairs.sort(key=lambda item: item.geometry_score, reverse=True)
    deduplicated: list[HeadCandidate] = []
    for candidate in pairs:
        if not any(
            abs(candidate.center[1] - other.center[1]) <= config.candidate_dedup_y_px
            and abs(candidate.bar_gap_px - other.bar_gap_px) <= config.candidate_dedup_y_px
            for other in deduplicated
        ):
            deduplicated.append(candidate)
    return deduplicated


__all__ = [
    "GapScore",
    "HeadCandidate",
    "HorizontalCandidate",
    "horizontal_candidates",
    "paired_head_candidates",
    "score_gap_columns",
]
