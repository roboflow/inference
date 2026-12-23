"""Geometry input wire types and immutable runtime values."""

import json

import pytest
from roboflow_workflows.v2.data.errors import ContractError
from roboflow_workflows.v2.data.geometry_kinds import (
    LABELED_POINTS_KIND,
    POINT_KIND,
    ZONE_KIND,
)


@pytest.mark.parametrize(
    "kind,wire,expected",
    [
        (POINT_KIND, [-4.5, 800], (-4.5, 800.0)),
        (ZONE_KIND, [[-2, 0], [2, 2], [4, 2]], ((-2.0, 0.0), (2.0, 2.0), (4.0, 2.0))),
        (
            LABELED_POINTS_KIND,
            [
                {"x": 2, "y": 1},
                [0, 2, 0],
                [-2, 5, True],
                [1, 1],
                {"x": 4, "y": 7, "positive": False},
            ],
            (
                (2.0, 1.0, True),
                (0.0, 2.0, False),
                (-2.0, 5.0, True),
                (1.0, 1.0, True),
                (4.0, 7.0, False),
            ),
        ),
        (LABELED_POINTS_KIND, [], ()),
    ],
)
def test_geometry_round_trip(kind, wire, expected):
    payload = kind.to_payload(wire)
    kind.check(payload)
    wire.clear()
    assert payload == expected
    assert (
        kind.to_payload(json.loads(json.dumps(kind.to_serialized(payload)))) == expected
    )
    with pytest.raises(ContractError):
        kind.check(list(payload))


@pytest.mark.parametrize(
    "kind,value",
    [
        (POINT_KIND, [0]),
        (POINT_KIND, [1, True]),
        (POINT_KIND, [0, float("inf")]),
        (POINT_KIND, ["0", 1]),
        (ZONE_KIND, [[0, 0], [1, 1]]),
        (ZONE_KIND, [[[0, 0], [1, 1], [2, 3]]] * 3),
        (ZONE_KIND, [[0, 0], [1, float("nan")], [2, 2]]),
        (LABELED_POINTS_KIND, [{"x": 1, "y": 1, "other": "x"}]),
        (LABELED_POINTS_KIND, [{"x": 0}]),
        (LABELED_POINTS_KIND, [[0, 0, 1.0]]),
        (LABELED_POINTS_KIND, [[0, 0, "yes"]]),
        (LABELED_POINTS_KIND, [[0, 0, 2]]),
    ],
)
def test_geometry_rejects_malformed_values(kind, value):
    with pytest.raises(ContractError):
        kind.to_payload(value)
