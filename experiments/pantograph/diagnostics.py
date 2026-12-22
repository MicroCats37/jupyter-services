"""JSON-safe diagnostics and six notebook views for V2/V3."""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from .features import SharedFeatures, to_numpy
from .head import HeadCandidate, HorizontalCandidate, Line
from .measurement import ProfileMeasurement
from .profiles import ProfileEdge, ProfileObservation

MULTIPROFILE_VIEW_NAMES = (
    "original_roi_prediction",
    "normal_gradient_bars",
    "gap_columns_coverage",
    "head_candidates_scores",
    "grouped_profiles_ids",
    "geometry_intersections",
)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, "to_dict"):
        return json_safe(value.to_dict())
    return str(value)


def _rgb_chw(image: Any) -> np.ndarray:
    array = to_numpy(image).astype(np.float32, copy=False)
    if array.ndim == 2:
        array = np.repeat(array[None], 3, axis=0)
    if array.ndim != 3 or array.shape[0] not in (1, 3):
        raise ValueError("diagnostic image must be HW or CHW")
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    high = float(array.max(initial=0.0))
    if high > 1.0:
        array = array / max(high, 1e-8)
    return np.clip(array, 0.0, 1.0).copy()


def _embed(feature: Any, features: SharedFeatures) -> np.ndarray:
    original = _rgb_chw(features.original)
    result = np.zeros_like(original)
    x0, y0, x1, y1 = features.roi_xyxy
    local = _rgb_chw(feature)
    result[:, y0:y1, x0:x1] = local[:, : y1 - y0, : x1 - x0]
    return result


def _draw_line(image: np.ndarray, line: Line, color: tuple[float, float, float], width: int = 1) -> None:
    height, image_width = image.shape[1:]
    distance = max(2, int(math.dist(*line)) + 1)
    xs = np.rint(np.linspace(line[0][0], line[1][0], distance)).astype(int)
    ys = np.rint(np.linspace(line[0][1], line[1][1], distance)).astype(int)
    for offset in range(-width + 1, width):
        valid = (xs >= 0) & (xs < image_width) & (ys + offset >= 0) & (ys + offset < height)
        image[:, ys[valid] + offset, xs[valid]] = np.asarray(color)[:, None]


def _translated_candidate_line(candidate: HorizontalCandidate, features: SharedFeatures) -> Line:
    x0, y0, _, _ = features.roi_xyxy
    return tuple((point[0] + x0, point[1] + y0) for point in candidate.line)  # type: ignore[return-value]


def build_diagnostic_views(
    features: SharedFeatures,
    horizontal: Iterable[HorizontalCandidate],
    head: HeadCandidate | None,
    edges: Iterable[ProfileEdge],
    observations: Iterable[ProfileObservation],
    measurements: Iterable[ProfileMeasurement],
) -> dict[str, np.ndarray]:
    original = _rgb_chw(features.original)
    gradient = _embed(features.horizontal, features)
    gap = gradient.copy()
    candidates_panel = original.copy()
    profiles_panel = original.copy()
    geometry_panel = original.copy()

    for index, candidate in enumerate(horizontal):
        strength = max(0.2, 1.0 - index * 0.1)
        _draw_line(candidates_panel, _translated_candidate_line(candidate, features), (strength, 0.3, 1.0 - strength / 2.0))
    if head is not None:
        _draw_line(geometry_panel, (head.a, head.b), (0.0, 1.0, 1.0), 2)
        _draw_line(candidates_panel, (head.a, head.b), (0.0, 1.0, 0.0), 2)
        x0, y0, x1, y1 = features.roi_xyxy
        column_width = max(1.0, head.width_px / max(1, len(head.gap.column_scores)))
        for index, score in enumerate(head.gap.column_scores):
            x = head.a[0] + (index + 0.5) * column_width
            color = (1.0, 0.0, 0.0) if score is None else (0.0, min(1.0, 0.3 + score), 0.2)
            _draw_line(gap, ((x, head.a[1]), (x, min(float(y1 - 1), head.a[1] + head.bar_gap_px))), color)
    for edge in edges:
        _draw_line(profiles_panel, edge.line, (1.0, 0.7, 0.0))
    for observation in observations:
        _draw_line(profiles_panel, observation.line, (0.0, 1.0, 0.0), 2)
        _draw_line(geometry_panel, observation.line, (1.0, 0.7, 0.0), 2)
    for measurement in measurements:
        if measurement.intersection is not None:
            point = measurement.intersection
            _draw_line(geometry_panel, ((point[0] - 4, point[1]), (point[0] + 4, point[1])), (1.0, 0.0, 1.0), 2)
            _draw_line(geometry_panel, ((point[0], point[1] - 4), (point[0], point[1] + 4)), (1.0, 0.0, 1.0), 2)
    return dict(
        zip(
            MULTIPROFILE_VIEW_NAMES,
            (original, gradient, gap, candidates_panel, profiles_panel, geometry_panel),
            strict=True,
        )
    )


__all__ = ["MULTIPROFILE_VIEW_NAMES", "build_diagnostic_views", "json_safe"]
