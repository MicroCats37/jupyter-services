"""Near-vertical edge extraction and grouping into physical profiles."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .config import MultiProfileConfig
from .features import SharedFeatures, to_numpy
from .head import HeadCandidate, Line


@dataclass(frozen=True)
class ProfileEdge:
    line: Line
    score: float
    support_px: int
    angle_degrees: float

    @property
    def x_at_head(self) -> float:
        return (self.line[0][0] + self.line[1][0]) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": [list(point) for point in self.line],
            "score": self.score,
            "support_px": self.support_px,
            "angle_degrees": self.angle_degrees,
        }


@dataclass(frozen=True)
class ProfileObservation:
    line: Line
    left_edge: ProfileEdge
    right_edge: ProfileEdge
    width_px: float
    score: float
    ambiguous: bool = False

    @property
    def x_at_head(self) -> float:
        return (self.line[0][0] + self.line[1][0]) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": [list(point) for point in self.line],
            "left_edge": self.left_edge.to_dict(),
            "right_edge": self.right_edge.to_dict(),
            "width_px": self.width_px,
            "score": self.score,
            "ambiguous": self.ambiguous,
        }


def _fit_edge(evidence: np.ndarray, x_start: int, x_stop: int, y_stop: int, x0: int, y0: int) -> ProfileEdge | None:
    patch = evidence[:y_stop, x_start:x_stop]
    if patch.size == 0:
        return None
    threshold = max(float(np.quantile(patch, 0.75)), np.finfo(np.float32).eps)
    rows, columns = np.nonzero(patch >= threshold)
    if rows.size < 2:
        return None
    xs = columns.astype(np.float64) + x_start
    ys = rows.astype(np.float64)
    slope, intercept = np.polyfit(ys, xs, 1)
    angle = math.degrees(math.atan(slope))
    top_y, bottom_y = float(ys.min()), float(ys.max())
    line = (
        (float(intercept + slope * top_y + x0), top_y + y0),
        (float(intercept + slope * bottom_y + x0), bottom_y + y0),
    )
    return ProfileEdge(
        line=line,
        score=float(patch[rows, columns].mean()),
        support_px=int(rows.size),
        angle_degrees=angle,
    )


def profile_edges(
    features: SharedFeatures,
    head: HeadCandidate,
    config: MultiProfileConfig,
) -> list[ProfileEdge]:
    evidence = to_numpy(features.vertical).astype(np.float32, copy=False)
    x0, y0, _, _ = features.roi_xyxy
    local_head_y = int(round(head.center[1] - y0))
    y_stop = min(evidence.shape[0], max(2, local_head_y + 1))
    if y_stop < config.min_profile_height_px:
        return []
    scores = evidence[:y_stop].mean(axis=0)
    positive = scores[scores > np.finfo(np.float32).eps]
    if positive.size == 0:
        return []
    threshold = float(np.quantile(positive, config.profile_score_quantile))
    active = scores >= threshold
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(active):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(active)))

    merged: list[tuple[int, int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= config.profile_edge_merge_px:
            merged[-1] = (merged[-1][0], run[1])
        else:
            merged.append(run)
    edges = [
        edge
        for run in merged
        if (edge := _fit_edge(evidence, run[0], run[1], y_stop, x0, y0)) is not None
        and edge.support_px >= config.min_profile_height_px
        and config.profile_angle_degrees[0] <= edge.angle_degrees <= config.profile_angle_degrees[1]
    ]
    return sorted(edges, key=lambda edge: edge.x_at_head)[: config.max_profile_candidates * 2]


def group_profile_edges(
    edges: list[ProfileEdge],
    config: MultiProfileConfig,
) -> tuple[list[ProfileObservation], list[str]]:
    """Pair compatible edges once so one two-edge profile becomes one observation."""

    remaining = set(range(len(edges)))
    observations: list[ProfileObservation] = []
    rejections: list[str] = []
    possible: list[tuple[float, int, int]] = []
    for left_index, left in enumerate(edges):
        for right_index in range(left_index + 1, len(edges)):
            right = edges[right_index]
            width = right.x_at_head - left.x_at_head
            if config.min_profile_width_px <= width <= config.max_profile_width_px:
                angle_delta = abs(left.angle_degrees - right.angle_degrees)
                possible.append((angle_delta + width * 1e-3, left_index, right_index))
    for _, left_index, right_index in sorted(possible):
        if left_index not in remaining or right_index not in remaining:
            continue
        left, right = edges[left_index], edges[right_index]
        width = right.x_at_head - left.x_at_head
        top = (
            ((left.line[0][0] + right.line[0][0]) / 2.0),
            ((left.line[0][1] + right.line[0][1]) / 2.0),
        )
        bottom = (
            ((left.line[1][0] + right.line[1][0]) / 2.0),
            ((left.line[1][1] + right.line[1][1]) / 2.0),
        )
        observations.append(
            ProfileObservation(
                line=(top, bottom),
                left_edge=left,
                right_edge=right,
                width_px=width,
                score=min(left.score, right.score),
            )
        )
        remaining.remove(left_index)
        remaining.remove(right_index)
    for index in sorted(remaining):
        rejections.append(f"unpaired profile edge at x={edges[index].x_at_head:.2f}")
    return observations, rejections


def detect_profiles(
    features: SharedFeatures,
    head: HeadCandidate,
    config: MultiProfileConfig,
) -> tuple[list[ProfileObservation], list[ProfileEdge], list[str]]:
    edges = profile_edges(features, head, config)
    observations, rejections = group_profile_edges(edges, config)
    return observations[: config.max_profile_candidates], edges, rejections


__all__ = [
    "ProfileEdge",
    "ProfileObservation",
    "detect_profiles",
    "group_profile_edges",
    "profile_edges",
]
