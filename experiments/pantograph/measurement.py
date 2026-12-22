"""Independent projected intersections and optional physical classification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .head import Line, Point


@dataclass(frozen=True)
class ProfileMeasurement:
    valid: bool
    reason: str | None
    intersection: Point | None
    t: float | None
    relative_offset: float | None
    offset_cm: float | None
    zone: str
    calibrated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reason": self.reason,
            "P": list(self.intersection) if self.intersection is not None else None,
            "t": self.t,
            "relative_offset": self.relative_offset,
            "offset_cm": self.offset_cm,
            "zone": self.zone,
            "calibrated": self.calibrated,
            "electrical_contact_confirmed": False,
        }


def classify_offset_cm(
    offset_cm: float,
    *,
    span_cm: float = 120.0,
    central_span_cm: float = 80.0,
) -> str:
    central_limit = central_span_cm / 2.0
    span_limit = span_cm / 2.0
    if -central_limit <= offset_cm <= central_limit:
        return "dentro_de_zona"
    if -span_limit <= offset_cm < -central_limit:
        return "exceso_izquierdo"
    if central_limit < offset_cm <= span_limit:
        return "exceso_derecho"
    return "cruce_fuera"


def _cross(first: Point, second: Point) -> float:
    return first[0] * second[1] - first[1] * second[0]


def intersect_profile(
    head_line: Line,
    profile_line: Line,
    *,
    physical_span_cm: float | None,
    central_span_cm: float = 80.0,
    mirrored: bool = False,
    min_crossing_sine: float = 0.10,
) -> ProfileMeasurement:
    """Intersect two infinite image lines without clamping the head parameter."""

    a, b = head_line
    q, profile_end = profile_line
    v = (b[0] - a[0], b[1] - a[1])
    w = (profile_end[0] - q[0], profile_end[1] - q[1])
    v_norm = math.hypot(*v)
    w_norm = math.hypot(*w)

    def invalid(reason: str) -> ProfileMeasurement:
        return ProfileMeasurement(False, reason, None, None, None, None, "indeterminado", physical_span_cm is not None)

    if v_norm < 1.0 or w_norm < 1.0:
        return invalid("head or profile line is degenerate")
    denominator = _cross(v, w)
    crossing_sine = abs(denominator) / (v_norm * w_norm)
    if not math.isfinite(crossing_sine) or crossing_sine < min_crossing_sine:
        return invalid("head and profile lines are parallel or nearly parallel")
    q_minus_a = (q[0] - a[0], q[1] - a[1])
    t = _cross(q_minus_a, w) / denominator
    intersection = (a[0] + t * v[0], a[1] + t * v[1])
    oriented_t = 1.0 - t if mirrored else t
    relative_offset = oriented_t - 0.5
    values = (*intersection, t, relative_offset)
    if not all(math.isfinite(value) for value in values):
        return invalid("intersection is not finite")
    if physical_span_cm is None:
        return ProfileMeasurement(
            True,
            "physical scale is not calibrated; only relative projection is valid",
            intersection,
            t,
            relative_offset,
            None,
            "indeterminado_cm",
            False,
        )
    if not math.isfinite(physical_span_cm) or physical_span_cm <= 0.0:
        return invalid("physical_span_cm must be finite and positive")
    if (
        not math.isfinite(central_span_cm)
        or central_span_cm <= 0.0
        or central_span_cm > physical_span_cm
    ):
        return invalid("central_span_cm must be finite, positive, and no greater than physical_span_cm")
    offset_cm = relative_offset * physical_span_cm
    return ProfileMeasurement(
        True,
        None,
        intersection,
        t,
        relative_offset,
        offset_cm,
        classify_offset_cm(
            offset_cm,
            span_cm=physical_span_cm,
            central_span_cm=central_span_cm,
        ),
        True,
    )


__all__ = ["ProfileMeasurement", "classify_offset_cm", "intersect_profile"]
