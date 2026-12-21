import json

import pytest

from experiments.pantograph.geometry import project


@pytest.mark.parametrize(
    ("d_cm", "expected_zone"),
    [
        (-61, "cruce_fuera"),
        (-60, "exceso_izquierdo"),
        (-41, "exceso_izquierdo"),
        (-40, "dentro_de_zona"),
        (0, "dentro_de_zona"),
        (40, "dentro_de_zona"),
        (41, "exceso_derecho"),
        (60, "exceso_derecho"),
        (61, "cruce_fuera"),
    ],
)
def test_central_zone_boundary_matrix(d_cm, expected_zone):
    result = project((0, 0), (120, 0), (d_cm + 60, 25))

    assert result.zone == expected_zone
    assert result.d_cm == pytest.approx(d_cm)
    assert result.t == pytest.approx((d_cm + 60) / 120)
    assert result.p == pytest.approx((d_cm + 60, 25))
    assert result.projected_p == pytest.approx((d_cm + 60, 0))


def test_projection_returns_operational_geometry_for_overlays():
    result = project((0, 0), (12, 12), (12, 0))

    assert result.is_valid
    assert result.c == pytest.approx((6, 6))
    assert result.p == (12.0, 0.0)
    assert result.projected_p == pytest.approx((6, 6))
    assert result.limit_left == pytest.approx((2, 2))
    assert result.limit_right == pytest.approx((10, 10))
    assert result.t == pytest.approx(0.5)
    assert result.d_cm == pytest.approx(0)
    json.dumps(result.to_dict(), allow_nan=False)


def test_projection_preserves_unsaturated_parameter():
    result = project((0, 0), (120, 0), (150, 10))

    assert result.t == pytest.approx(1.25)
    assert result.d_cm == pytest.approx(90)
    assert result.p == (150.0, 10.0)
    assert result.projected_p == pytest.approx((150, 0))
    assert result.zone == "cruce_fuera"


def test_endpoints_are_normalized_to_image_left_to_right():
    forward = project((0, 0), (120, 0), (90, 10))
    reversed_endpoints = project((120, 0), (0, 0), (90, 10))

    assert reversed_endpoints == forward
    assert reversed_endpoints.a == (0.0, 0.0)
    assert reversed_endpoints.b == (120.0, 0.0)


@pytest.mark.parametrize(
    ("a", "b", "p", "reason_fragment"),
    [
        ((0, 0), (0, 0), (1, 1), "degenerate"),
        ((0, 0), (0.5, 0), (1, 1), "minimum usable span"),
        ((0, 0), (120, 0), (float("nan"), 1), "finite two-dimensional"),
        ((0, 0, 1), (120, 0), (1, 1), "finite two-dimensional"),
        ((0, 0), (120, 0), None, "finite two-dimensional"),
    ],
)
def test_invalid_or_insufficient_geometry_is_indeterminate(a, b, p, reason_fragment):
    result = project(a, b, p)

    assert result.state == "indeterminado"
    assert not result.is_valid
    assert result.projected_p is None
    assert result.t is None
    assert result.d_cm is None
    assert reason_fragment in result.reason
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    ("dimensions", "reason_fragment"),
    [
        ({"span_cm": 0}, "span_cm"),
        ({"span_cm": float("inf")}, "span_cm"),
        ({"central_span_cm": 0}, "central_span_cm"),
        ({"span_cm": 80, "central_span_cm": 120}, "central_span_cm"),
    ],
)
def test_invalid_physical_dimensions_are_indeterminate(dimensions, reason_fragment):
    result = project((0, 0), (120, 0), (60, 0), **dimensions)

    assert result.state == "indeterminado"
    assert reason_fragment in result.reason
    json.dumps(result.to_dict(), allow_nan=False)
