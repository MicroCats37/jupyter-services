"""Pure pantograph geometry for A, B, C, P and the central-zone rule.

This contract is intentionally separate from the production worker's manual
axis/span calibration. In this experiment:

* A and B are the physical ends of the straight contact strip, never ROI edges.
* C is the center of the rectified straight section AB.
* P is the profile/contact candidate recovered from image geometry.

Image geometry alone does not prove electrical contact. Lens distortion and
perspective must be corrected and validated against physical references before
the centimetre result is treated as a calibrated measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Point = tuple[float, float]

Zone = Literal[
    "dentro_de_zona",
    "exceso_izquierdo",
    "exceso_derecho",
    "cruce_fuera",
    "indeterminado",
]

SPAN_CM = 120.0
CENTRAL_SPAN_CM = 80.0
MIN_SPAN_PX = 1.0


def _point(value: object) -> Point | None:
    """Return a finite two-dimensional point, or ``None`` if invalid."""

    if isinstance(value, (str, bytes)):
        return None

    try:
        if len(value) != 2:  # type: ignore[arg-type]
            return None
        x, y = value  # type: ignore[misc]
        if isinstance(x, bool) or isinstance(y, bool):
            return None
        point = (float(x), float(y))
    except (TypeError, ValueError, OverflowError):
        return None

    return point if all(math.isfinite(coordinate) for coordinate in point) else None


def _serialized_point(point: Point | None) -> list[float] | None:
    return list(point) if point is not None else None


@dataclass(frozen=True)
class Centrality:
    """Serializable result of projecting contact candidate P onto AB."""

    zone: Zone
    a: Point | None
    b: Point | None
    c: Point | None
    p: Point | None
    projected_p: Point | None
    limit_left: Point | None
    limit_right: Point | None
    t: float | None
    d_cm: float | None
    span_cm: float | None
    central_span_cm: float | None
    reason: str | None = None

    @property
    def state(self) -> Zone:
        return self.zone

    @property
    def is_valid(self) -> bool:
        return self.zone != "indeterminado"

    def to_dict(self) -> dict[str, object]:
        """Return overlay and metric data using only JSON-native values."""

        return {
            "state": self.state,
            "reason": self.reason,
            "a": _serialized_point(self.a),
            "b": _serialized_point(self.b),
            "c": _serialized_point(self.c),
            "p": _serialized_point(self.p),
            "projected_p": _serialized_point(self.projected_p),
            "limit_left": _serialized_point(self.limit_left),
            "limit_right": _serialized_point(self.limit_right),
            "t": self.t,
            "d_cm": self.d_cm,
            "span_cm": self.span_cm,
            "central_span_cm": self.central_span_cm,
        }


def project(
    a: object,
    b: object,
    p: object,
    *,
    span_cm: float = SPAN_CM,
    central_span_cm: float = CENTRAL_SPAN_CM,
) -> Centrality:
    """Project P onto AB and classify it using the central-zone rule.

    A and B are normalized to image-left/image-right order. ``t`` is never
    clamped: values outside ``[0, 1]`` retain projected crossings beyond the
    physical straight section. A mirrored camera therefore needs an explicit
    physical-orientation convention outside this geometry function.
    """

    point_a = _point(a)
    point_b = _point(b)
    point_p = _point(p)

    try:
        resolved_span_cm = float(span_cm)
        resolved_central_span_cm = float(central_span_cm)
    except (TypeError, ValueError, OverflowError):
        resolved_span_cm = None
        resolved_central_span_cm = None

    if resolved_span_cm is not None and not math.isfinite(resolved_span_cm):
        resolved_span_cm = None
    if resolved_central_span_cm is not None and not math.isfinite(
        resolved_central_span_cm
    ):
        resolved_central_span_cm = None

    def indeterminate(reason: str) -> Centrality:
        return Centrality(
            zone="indeterminado",
            a=point_a,
            b=point_b,
            c=None,
            p=point_p,
            projected_p=None,
            limit_left=None,
            limit_right=None,
            t=None,
            d_cm=None,
            span_cm=resolved_span_cm,
            central_span_cm=resolved_central_span_cm,
            reason=reason,
        )

    if point_a is None or point_b is None or point_p is None:
        return indeterminate("A, B and P must be finite two-dimensional points")

    if resolved_span_cm is None or resolved_span_cm <= 0.0:
        return indeterminate("span_cm must be finite and greater than zero")

    if (
        resolved_central_span_cm is None
        or resolved_central_span_cm <= 0.0
        or resolved_central_span_cm > resolved_span_cm
    ):
        return indeterminate(
            "central_span_cm must be finite, positive and no greater than span_cm"
        )

    if point_b[0] < point_a[0]:
        point_a, point_b = point_b, point_a

    vx = point_b[0] - point_a[0]
    vy = point_b[1] - point_a[1]
    squared_length = vx * vx + vy * vy
    if squared_length < MIN_SPAN_PX * MIN_SPAN_PX:
        return Centrality(
            zone="indeterminado",
            a=point_a,
            b=point_b,
            c=None,
            p=point_p,
            projected_p=None,
            limit_left=None,
            limit_right=None,
            t=None,
            d_cm=None,
            span_cm=resolved_span_cm,
            central_span_cm=resolved_central_span_cm,
            reason="AB is degenerate or shorter than the minimum usable span",
        )

    t = (
        (point_p[0] - point_a[0]) * vx + (point_p[1] - point_a[1]) * vy
    ) / squared_length
    projected_p = (point_a[0] + t * vx, point_a[1] + t * vy)
    d_cm = (t - 0.5) * resolved_span_cm

    side_fraction = (resolved_span_cm - resolved_central_span_cm) / (
        2.0 * resolved_span_cm
    )
    point_c = (point_a[0] + vx / 2.0, point_a[1] + vy / 2.0)
    limit_left = (
        point_a[0] + side_fraction * vx,
        point_a[1] + side_fraction * vy,
    )
    limit_right = (
        point_a[0] + (1.0 - side_fraction) * vx,
        point_a[1] + (1.0 - side_fraction) * vy,
    )

    # Classify with the equivalent fractions on AB. This keeps the exact
    # inclusive limits stable when d_cm lands a few ULPs beyond +/-40.
    central_start = side_fraction
    central_end = 1.0 - side_fraction
    if central_start <= t <= central_end:
        zone: Zone = "dentro_de_zona"
    elif 0.0 <= t < central_start:
        zone = "exceso_izquierdo"
    elif central_end < t <= 1.0:
        zone = "exceso_derecho"
    else:
        zone = "cruce_fuera"

    return Centrality(
        zone=zone,
        a=point_a,
        b=point_b,
        c=point_c,
        p=point_p,
        projected_p=projected_p,
        limit_left=limit_left,
        limit_right=limit_right,
        t=t,
        d_cm=d_cm,
        span_cm=resolved_span_cm,
        central_span_cm=resolved_central_span_cm,
    )


__all__ = [
    "CENTRAL_SPAN_CM",
    "MIN_SPAN_PX",
    "SPAN_CM",
    "Centrality",
    "Point",
    "Zone",
    "project",
]
