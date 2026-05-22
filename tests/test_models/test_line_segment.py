import math

import pytest

from computational_geometry.models import LineSegment, Point


def make_segment(
    start_coordinates: tuple[float, ...],
    end_coordinates: tuple[float, ...],
) -> LineSegment:
    return LineSegment(Point(start_coordinates), Point(end_coordinates))


class TestLineSegmentConstruction:
    def test_creates_segment_from_two_points(self) -> None:
        start = Point((0.0, 0.0))
        end = Point((3.0, 4.0))
        segment = LineSegment(start, end)

        assert segment.start == start
        assert segment.end == end

    @pytest.mark.parametrize(
        ('start_coordinates', 'end_coordinates'),
        [
            ((1.0,), (5.0,)),
            ((0.0, 0.0), (3.0, 4.0)),
            ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
            ((0.0, 1.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_creates_segment_with_equal_dimensions(
        self,
        start_coordinates: tuple[float, ...],
        end_coordinates: tuple[float, ...],
    ) -> None:
        segment = make_segment(start_coordinates, end_coordinates)

        assert segment.start.coordinates == start_coordinates
        assert segment.end.coordinates == end_coordinates

    @pytest.mark.parametrize(
        ('start_coordinates', 'end_coordinates'),
        [
            ((2.0,), (2.0, 3.0)),
            ((3.0, 4.0), (3.0, 4.0, 12.0)),
            ((1.0, 2.0, 3.0), (1.0, 2.0)),
        ],
        ids=['1d_to_2d', '2d_to_3d', '3d_to_2d'],
    )
    def test_creates_segment_with_different_dimensions(
        self,
        start_coordinates: tuple[float, ...],
        end_coordinates: tuple[float, ...],
    ) -> None:
        segment = make_segment(start_coordinates, end_coordinates)

        assert segment.start.coordinates == start_coordinates
        assert segment.end.coordinates == end_coordinates


class TestLineSegmentEquality:
    def test_equal_segments_with_same_endpoints(self) -> None:
        first = make_segment((1.0, 2.0), (3.0, 4.0))
        second = make_segment((1.0, 2.0), (3.0, 4.0))

        assert first == second

    def test_not_equal_segments_with_different_start(self) -> None:
        first = make_segment((1.0, 2.0), (3.0, 4.0))
        second = make_segment((0.0, 2.0), (3.0, 4.0))

        assert first != second

    def test_not_equal_segments_with_different_end(self) -> None:
        first = make_segment((1.0, 2.0), (3.0, 4.0))
        second = make_segment((1.0, 2.0), (3.0, 5.0))

        assert first != second

    def test_not_equal_to_non_segment_object(self) -> None:
        segment = make_segment((1.0, 2.0), (3.0, 4.0))

        assert segment != ((1.0, 2.0), (3.0, 4.0))
        assert segment != 'LineSegment(...)'


class TestLineSegmentLength:
    @pytest.mark.parametrize(
        'coordinates',
        [
            (1.0,),
            (1.0, 2.0),
            (1.0, 2.0, 3.0),
            (1.0, 2.0, 3.0, 4.0),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_length_is_zero_when_endpoints_are_equal(
        self,
        coordinates: tuple[float, ...],
    ) -> None:
        segment = make_segment(coordinates, coordinates)

        assert segment.length() == 0.0

    @pytest.mark.parametrize(
        ('start_coordinates', 'end_coordinates', 'expected_length'),
        [
            ((2.0,), (5.0,), 3.0),
            ((0.0, 0.0), (3.0, 4.0), 5.0),
            ((0.0, 0.0, 0.0), (1.0, 2.0, 2.0), 3.0),
            ((0.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0), 2.0),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_length_with_equal_dimensions(
        self,
        start_coordinates: tuple[float, ...],
        end_coordinates: tuple[float, ...],
        expected_length: float,
    ) -> None:
        segment = make_segment(start_coordinates, end_coordinates)

        assert segment.length() == expected_length

    @pytest.mark.parametrize(
        ('start_coordinates', 'end_coordinates', 'expected_length'),
        [
            ((2.0,), (2.0, 3.0), 3.0),
            ((3.0, 4.0), (3.0, 4.0, 12.0), 12.0),
            ((1.0, 2.0, 3.0), (1.0, 2.0), 3.0),
            ((1.0, 2.0), (1.0, 2.0, 3.0, 4.0), 5.0),
            ((5.0,), (5.0, 0.0, 0.0), 0.0),
        ],
        ids=[
            '1d_to_2d',
            '2d_to_3d',
            '3d_to_2d',
            '2d_to_4d',
            '1d_to_3d_shared_prefix',
        ],
    )
    def test_length_with_different_dimensions(
        self,
        start_coordinates: tuple[float, ...],
        end_coordinates: tuple[float, ...],
        expected_length: float,
    ) -> None:
        segment = make_segment(start_coordinates, end_coordinates)

        assert segment.length() == expected_length

    @pytest.mark.parametrize(
        ('start_coordinates', 'end_coordinates', 'expected_length'),
        [
            ((-2.0,), (1.0,), 3.0),
            ((-1.0, -2.0), (2.0, 2.0), math.sqrt(3**2 + 4**2)),
            ((-1.0, 0.0, 2.0), (2.0, -2.0), math.sqrt(3**2 + 2**2 + 2**2)),
            ((-1.0, -2.0), (-1.0, -2.0, 3.0), 3.0),
        ],
        ids=[
            '1d_equal_dims',
            '2d_equal_dims',
            '3d_to_2d',
            '2d_to_3d',
        ],
    )
    def test_length_with_negative_coordinates(
        self,
        start_coordinates: tuple[float, ...],
        end_coordinates: tuple[float, ...],
        expected_length: float,
    ) -> None:
        segment = make_segment(start_coordinates, end_coordinates)

        assert segment.length() == expected_length


class TestLineSegmentMidpoint:
    @pytest.mark.parametrize(
        'coordinates',
        [
            (4.0,),
            (1.0, 2.0),
            (1.0, 2.0, 3.0),
            (1.0, 2.0, 3.0, 4.0),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_midpoint_equals_endpoints_when_they_are_the_same(
        self,
        coordinates: tuple[float, ...],
    ) -> None:
        segment = make_segment(coordinates, coordinates)

        assert segment.midpoint() == Point(coordinates)

    @pytest.mark.parametrize(
        ('start_coordinates', 'end_coordinates', 'expected_midpoint'),
        [
            ((0.0,), (4.0,), (2.0,)),
            ((0.0, 0.0), (4.0, 6.0), (2.0, 3.0)),
            ((0.0, 0.0, 0.0), (2.0, 4.0, 6.0), (1.0, 2.0, 3.0)),
            ((0.0, 0.0, 0.0, 0.0), (4.0, 2.0, 0.0, 8.0), (2.0, 1.0, 0.0, 4.0)),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_midpoint_with_equal_dimensions(
        self,
        start_coordinates: tuple[float, ...],
        end_coordinates: tuple[float, ...],
        expected_midpoint: tuple[float, ...],
    ) -> None:
        segment = make_segment(start_coordinates, end_coordinates)

        assert segment.midpoint() == Point(expected_midpoint)

    @pytest.mark.parametrize(
        ('start_coordinates', 'end_coordinates', 'expected_midpoint'),
        [
            ((0.0,), (0.0, 4.0), (0.0, 2.0)),
            ((0.0, 0.0), (0.0, 0.0, 6.0), (0.0, 0.0, 3.0)),
            ((1.0, 2.0, 3.0), (5.0, 6.0), (3.0, 4.0, 1.5)),
        ],
        ids=['1d_to_2d', '2d_to_3d', '3d_to_2d'],
    )
    def test_midpoint_with_different_dimensions(
        self,
        start_coordinates: tuple[float, ...],
        end_coordinates: tuple[float, ...],
        expected_midpoint: tuple[float, ...],
    ) -> None:
        segment = make_segment(start_coordinates, end_coordinates)

        assert segment.midpoint() == Point(expected_midpoint)

    @pytest.mark.parametrize(
        ('start_coordinates', 'end_coordinates', 'expected_midpoint'),
        [
            ((-4.0,), (2.0,), (-1.0,)),
            ((-2.0, 0.0), (2.0, 4.0), (0.0, 2.0)),
            ((-2.0, 0.0), (-2.0, 0.0, 4.0), (-2.0, 0.0, 2.0)),
        ],
        ids=['1d_equal_dims', '2d_equal_dims', '2d_to_3d'],
    )
    def test_midpoint_with_negative_coordinates(
        self,
        start_coordinates: tuple[float, ...],
        end_coordinates: tuple[float, ...],
        expected_midpoint: tuple[float, ...],
    ) -> None:
        segment = make_segment(start_coordinates, end_coordinates)

        assert segment.midpoint() == Point(expected_midpoint)
