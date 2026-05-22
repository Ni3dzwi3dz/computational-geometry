import math

import pytest

from computational_geometry.models import Point


class TestPointConstruction:
    def test_creates_point_from_tuple(self) -> None:
        point = Point((1.0, 2.0, 3.0))

        assert point.coordinates == (1.0, 2.0, 3.0)

    def test_creates_one_dimensional_point(self) -> None:
        point = Point((5.0,))

        assert point.coordinates == (5.0,)

    def test_rejects_empty_coordinates(self) -> None:
        with pytest.raises(ValueError, match='at least one coordinate'):
            Point(())

    def test_from_sequence_accepts_list(self) -> None:
        point = Point.from_sequence([1.0, 2.0])

        assert point.coordinates == (1.0, 2.0)

    def test_from_sequence_accepts_tuple(self) -> None:
        point = Point.from_sequence((3.0, 4.0, 5.0))

        assert point.coordinates == (3.0, 4.0, 5.0)

    def test_from_sequence_rejects_empty_sequence(self) -> None:
        with pytest.raises(ValueError, match='at least one coordinate'):
            Point.from_sequence([])


class TestPointDimension:
    @pytest.mark.parametrize(
        ('coordinates', 'expected_dimension'),
        [
            ((0.0,), 1),
            ((1.0, 2.0), 2),
            ((1.0, 2.0, 3.0, 4.0), 4),
        ],
    )
    def test_dimension_matches_coordinate_count(
        self,
        coordinates: tuple[float, ...],
        expected_dimension: int,
    ) -> None:
        point = Point(coordinates)

        assert point.dimension == expected_dimension

    @pytest.mark.parametrize(
        ('coordinates', 'expected_length'),
        [
            ((0.0,), 1),
            ((1.0, 2.0), 2),
            ((1.0, 2.0, 3.0, 4.0), 4),
        ],
    )
    def test_len_matches_coordinate_count(
        self,
        coordinates: tuple[float, ...],
        expected_length: int,
    ) -> None:
        point = Point(coordinates)

        assert len(point) == expected_length


class TestPointSequenceAccess:
    def test_getitem_returns_coordinate(self) -> None:
        point = Point((10.0, 20.0, 30.0))

        assert point[0] == 10.0
        assert point[1] == 20.0
        assert point[2] == 30.0

    def test_getitem_supports_negative_index(self) -> None:
        point = Point((10.0, 20.0, 30.0))

        assert point[-1] == 30.0

    def test_getitem_raises_index_error_for_out_of_range(self) -> None:
        point = Point((1.0, 2.0))

        with pytest.raises(IndexError):
            _ = point[2]

    def test_iter_yields_coordinates_in_order(self) -> None:
        point = Point((1.0, 2.0, 3.0))

        assert list(point) == [1.0, 2.0, 3.0]

    def test_iter_on_one_dimensional_point(self) -> None:
        point = Point((7.0,))

        assert list(point) == [7.0]


class TestPointEquality:
    def test_equal_points_with_same_coordinates(self) -> None:
        first = Point((1.0, 2.0))
        second = Point((1.0, 2.0))

        assert first == second

    def test_not_equal_points_with_different_coordinates(self) -> None:
        first = Point((1.0, 2.0))
        second = Point((1.0, 3.0))

        assert first != second

    def test_not_equal_points_with_different_dimensions(self) -> None:
        first = Point((1.0, 2.0))
        second = Point((1.0, 2.0, 3.0))

        assert first != second

    def test_not_equal_to_non_point_object(self) -> None:
        point = Point((1.0, 2.0))

        assert point != (1.0, 2.0)
        assert point != 'Point(1.0, 2.0)'
        assert point != 42


class TestPointHash:
    def test_equal_points_have_equal_hash(self) -> None:
        first = Point((1.0, 2.0))
        second = Point((1.0, 2.0))

        assert hash(first) == hash(second)

    def test_point_can_be_used_in_set(self) -> None:
        first = Point((1.0, 2.0))
        second = Point((1.0, 2.0))
        third = Point((3.0, 4.0))

        assert {first, second, third} == {first, third}


class TestPointRepr:
    def test_repr_shows_coordinates(self) -> None:
        point = Point((1.0, 2.0))

        assert repr(point) == 'Point((1.0, 2.0))'

    def test_repr_for_one_dimensional_point(self) -> None:
        point = Point((5.0,))

        assert repr(point) == 'Point((5.0,))'


class TestPointDistanceTo:
    def test_distance_to_self_is_zero(self) -> None:
        point = Point((1.0, 2.0, 3.0))

        assert point.distance_to(point) == 0.0

    def test_distance_to_equal_point_is_zero(self) -> None:
        first = Point((1.0, 2.0))
        second = Point((1.0, 2.0))

        assert first.distance_to(second) == 0.0

    def test_distance_in_two_dimensions(self) -> None:
        origin = Point((0.0, 0.0))
        point = Point((3.0, 4.0))

        assert origin.distance_to(point) == 5.0

    def test_distance_in_one_dimension(self) -> None:
        first = Point((2.0,))
        second = Point((5.0,))

        assert first.distance_to(second) == 3.0

    def test_distance_is_symmetric(self) -> None:
        first = Point((1.0, 2.0))
        second = Point((4.0, 6.0))

        assert first.distance_to(second) == second.distance_to(first)

    def test_distance_pads_shorter_point_with_zero(self) -> None:
        first = Point((3.0, 4.0))
        second = Point((3.0, 4.0, 12.0))

        assert first.distance_to(second) == 12.0
        assert second.distance_to(first) == 12.0

    def test_distance_with_negative_coordinates(self) -> None:
        first = Point((-1.0, -2.0))
        second = Point((2.0, 2.0))

        assert first.distance_to(second) == math.sqrt(3**2 + 4**2)
