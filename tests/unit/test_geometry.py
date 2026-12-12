import numpy as np
import pytest

from walkway import geometry as geo

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)


def test_signed_distance_inside_outside_boundary():
    assert geo.signed_distance((5, 5), SQUARE) == pytest.approx(5.0)
    assert geo.signed_distance((13, 5), SQUARE) == pytest.approx(-3.0)
    assert geo.signed_distance((10, 5), SQUARE) == 0.0


def test_signed_distance_to_corner():
    assert geo.signed_distance((13, 14), SQUARE) == pytest.approx(-5.0)


def test_concave_polygon():
    l_shape = np.array([[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]], dtype=float)
    assert geo.point_in_polygon((2, 8), l_shape)
    assert not geo.point_in_polygon((8, 8), l_shape)


def test_best_signed_distance_prefers_containing_polygon():
    other = SQUARE + 100
    dist, idx = geo.best_signed_distance((105, 105), [SQUARE, other])
    assert idx == 1 and dist == pytest.approx(5.0)


def test_to_pixel_polygons_modes():
    norm = [[[0.1, 0.2], [0.5, 0.2], [0.5, 0.8]]]
    px = geo.to_pixel_polygons(norm, 200, 100, "auto")[0]
    assert px[0].tolist() == [20.0, 20.0]
    same = geo.to_pixel_polygons(norm, 200, 100, "pixel")[0]
    assert same[0].tolist() == [0.1, 0.2]
    with pytest.raises(ValueError):
        geo.to_pixel_polygons(norm, 200, 100, "bogus")


def test_overlap_ratio_and_foot_point():
    assert geo.overlap_ratio((0, 0, 10, 10), (5, 0, 20, 10)) == pytest.approx(0.5)
    assert geo.overlap_ratio((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0
    assert geo.foot_point((10, 20, 30, 80)) == (20.0, 80)
