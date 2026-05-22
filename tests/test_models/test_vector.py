import math

import pytest

from computational_geometry.models import Vector


class TestVectorConstruction:
    def test_creates_vector_from_tuple(self) -> None:
        vector = Vector((1.0, 2.0, 3.0))

        assert vector.coordinates == (1.0, 2.0, 3.0)

    def test_creates_one_dimensional_vector(self) -> None:
        vector = Vector((5.0,))

        assert vector.coordinates == (5.0,)

    def test_rejects_empty_coordinates(self) -> None:
        with pytest.raises(ValueError, match='at least one coordinate'):
            Vector(())

    def test_from_sequence_accepts_list(self) -> None:
        vector = Vector.from_sequence([1.0, 2.0])

        assert vector.coordinates == (1.0, 2.0)

    def test_from_sequence_accepts_tuple(self) -> None:
        vector = Vector.from_sequence((3.0, 4.0, 5.0))

        assert vector.coordinates == (3.0, 4.0, 5.0)

    def test_from_sequence_rejects_empty_sequence(self) -> None:
        with pytest.raises(ValueError, match='at least one coordinate'):
            Vector.from_sequence([])


class TestVectorDimension:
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
        vector = Vector(coordinates)

        assert vector.dimension == expected_dimension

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
        vector = Vector(coordinates)

        assert len(vector) == expected_length


class TestVectorSequenceAccess:
    def test_getitem_returns_coordinate(self) -> None:
        vector = Vector((10.0, 20.0, 30.0))

        assert vector[0] == 10.0
        assert vector[1] == 20.0
        assert vector[2] == 30.0

    def test_getitem_supports_negative_index(self) -> None:
        vector = Vector((10.0, 20.0, 30.0))

        assert vector[-1] == 30.0

    def test_getitem_raises_index_error_for_out_of_range(self) -> None:
        vector = Vector((1.0, 2.0))

        with pytest.raises(IndexError):
            _ = vector[2]

    def test_iter_yields_coordinates_in_order(self) -> None:
        vector = Vector((1.0, 2.0, 3.0))

        assert list(vector) == [1.0, 2.0, 3.0]

    def test_iter_on_one_dimensional_vector(self) -> None:
        vector = Vector((7.0,))

        assert list(vector) == [7.0]


class TestVectorEquality:
    def test_equal_vectors_with_same_coordinates(self) -> None:
        first = Vector((1.0, 2.0))
        second = Vector((1.0, 2.0))

        assert first == second

    def test_not_equal_vectors_with_different_coordinates(self) -> None:
        first = Vector((1.0, 2.0))
        second = Vector((1.0, 3.0))

        assert first != second

    def test_not_equal_vectors_with_different_dimensions(self) -> None:
        first = Vector((1.0, 2.0))
        second = Vector((1.0, 2.0, 3.0))

        assert first != second

    def test_not_equal_to_non_vector_object(self) -> None:
        vector = Vector((1.0, 2.0))

        assert vector != (1.0, 2.0)
        assert vector != 'Vector(1.0, 2.0)'
        assert vector != 42


class TestVectorHash:
    def test_equal_vectors_have_equal_hash(self) -> None:
        first = Vector((1.0, 2.0))
        second = Vector((1.0, 2.0))

        assert hash(first) == hash(second)

    def test_vector_can_be_used_in_set(self) -> None:
        first = Vector((1.0, 2.0))
        second = Vector((1.0, 2.0))
        third = Vector((3.0, 4.0))

        assert {first, second, third} == {first, third}


class TestVectorRepr:
    def test_repr_shows_coordinates(self) -> None:
        vector = Vector((1.0, 2.0))

        assert repr(vector) == 'Vector((1.0, 2.0))'

    def test_repr_for_one_dimensional_vector(self) -> None:
        vector = Vector((5.0,))

        assert repr(vector) == 'Vector((5.0,))'


class TestVectorLength:
    @pytest.mark.parametrize(
        'coordinates',
        [
            (0.0,),
            (0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_length_of_zero_vector_is_zero(
        self,
        coordinates: tuple[float, ...],
    ) -> None:
        vector = Vector(coordinates)

        assert vector.length == 0.0

    @pytest.mark.parametrize(
        ('coordinates', 'expected_length'),
        [
            ((3.0,), 3.0),
            ((3.0, 4.0), 5.0),
            ((1.0, 2.0, 2.0), 3.0),
            ((2.0, 0.0, 0.0, 0.0), 2.0),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_length_with_equal_dimensions(
        self,
        coordinates: tuple[float, ...],
        expected_length: float,
    ) -> None:
        vector = Vector(coordinates)

        assert vector.length == expected_length

    @pytest.mark.parametrize(
        ('coordinates', 'expected_length'),
        [
            ((-3.0,), 3.0),
            ((-3.0, 4.0), 5.0),
            ((1.0, -2.0, 2.0), 3.0),
            ((-2.0, 0.0, 0.0, -2.0), math.sqrt(8.0)),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_length_with_negative_coordinates(
        self,
        coordinates: tuple[float, ...],
        expected_length: float,
    ) -> None:
        vector = Vector(coordinates)

        assert vector.length == expected_length


class TestVectorAddition:
    @pytest.mark.parametrize(
        ('first_coordinates', 'second_coordinates', 'expected_coordinates'),
        [
            ((1.0,), (2.0,), (3.0,)),
            ((1.0, 2.0), (3.0, 4.0), (4.0, 6.0)),
            ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (5.0, 7.0, 9.0)),
            ((1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0), (6.0, 8.0, 10.0, 12.0)),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_addition_with_equal_dimensions(
        self,
        first_coordinates: tuple[float, ...],
        second_coordinates: tuple[float, ...],
        expected_coordinates: tuple[float, ...],
    ) -> None:
        first = Vector(first_coordinates)
        second = Vector(second_coordinates)

        assert first + second == Vector(expected_coordinates)

    @pytest.mark.parametrize(
        ('first_coordinates', 'second_coordinates', 'expected_coordinates'),
        [
            ((1.0,), (2.0, 3.0), (3.0, 3.0)),
            ((1.0, 2.0), (3.0,), (4.0, 2.0)),
            ((1.0, 2.0), (3.0, 4.0, 5.0), (4.0, 6.0, 5.0)),
            ((1.0, 2.0, 3.0), (4.0, 5.0), (5.0, 7.0, 3.0)),
        ],
        ids=['1d_to_2d', '2d_to_1d', '2d_to_3d', '3d_to_2d'],
    )
    def test_addition_with_different_dimensions(
        self,
        first_coordinates: tuple[float, ...],
        second_coordinates: tuple[float, ...],
        expected_coordinates: tuple[float, ...],
    ) -> None:
        first = Vector(first_coordinates)
        second = Vector(second_coordinates)

        assert first + second == Vector(expected_coordinates)
        assert second + first == Vector(expected_coordinates)


class TestVectorSubtraction:
    @pytest.mark.parametrize(
        ('first_coordinates', 'second_coordinates', 'expected_coordinates'),
        [
            ((5.0,), (2.0,), (3.0,)),
            ((5.0, 7.0), (3.0, 4.0), (2.0, 3.0)),
            ((5.0, 7.0, 9.0), (1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
            ((8.0, 10.0, 12.0, 14.0), (1.0, 2.0, 3.0, 4.0), (7.0, 8.0, 9.0, 10.0)),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_subtraction_with_equal_dimensions(
        self,
        first_coordinates: tuple[float, ...],
        second_coordinates: tuple[float, ...],
        expected_coordinates: tuple[float, ...],
    ) -> None:
        first = Vector(first_coordinates)
        second = Vector(second_coordinates)

        assert first - second == Vector(expected_coordinates)

    @pytest.mark.parametrize(
        ('first_coordinates', 'second_coordinates', 'expected_coordinates'),
        [
            ((5.0,), (2.0, 3.0), (3.0, -3.0)),
            ((5.0, 7.0), (3.0,), (2.0, 7.0)),
            ((5.0, 7.0), (3.0, 4.0, 1.0), (2.0, 3.0, -1.0)),
            ((5.0, 7.0, 9.0), (1.0, 2.0), (4.0, 5.0, 9.0)),
        ],
        ids=['1d_to_2d', '2d_to_1d', '2d_to_3d', '3d_to_2d'],
    )
    def test_subtraction_with_different_dimensions(
        self,
        first_coordinates: tuple[float, ...],
        second_coordinates: tuple[float, ...],
        expected_coordinates: tuple[float, ...],
    ) -> None:
        first = Vector(first_coordinates)
        second = Vector(second_coordinates)

        assert first - second == Vector(expected_coordinates)


class TestVectorScalarMultiplication:
    @pytest.mark.parametrize(
        ('coordinates', 'scalar', 'expected_coordinates'),
        [
            ((2.0,), 3.0, (6.0,)),
            ((1.0, 2.0), 3.0, (3.0, 6.0)),
            ((1.0, 2.0, 3.0), -1.0, (-1.0, -2.0, -3.0)),
            ((1.0, 2.0, 3.0, 4.0), 0.0, (0.0, 0.0, 0.0, 0.0)),
        ],
        ids=['1d', '2d', '3d_negative_scalar', '4d_zero_scalar'],
    )
    def test_scalar_multiplication(
        self,
        coordinates: tuple[float, ...],
        scalar: float,
        expected_coordinates: tuple[float, ...],
    ) -> None:
        vector = Vector(coordinates)

        assert vector * scalar == Vector(expected_coordinates)


class TestVectorScalarDivision:
    @pytest.mark.parametrize(
        ('coordinates', 'scalar', 'expected_coordinates'),
        [
            ((6.0,), 2.0, (3.0,)),
            ((4.0, 6.0), 2.0, (2.0, 3.0)),
            ((1.0, 2.0, 3.0), -1.0, (-1.0, -2.0, -3.0)),
            ((2.0, 4.0, 6.0, 8.0), 2.0, (1.0, 2.0, 3.0, 4.0)),
        ],
        ids=['1d', '2d', '3d_negative_scalar', '4d'],
    )
    def test_scalar_division(
        self,
        coordinates: tuple[float, ...],
        scalar: float,
        expected_coordinates: tuple[float, ...],
    ) -> None:
        vector = Vector(coordinates)

        assert vector / scalar == Vector(expected_coordinates)


class TestVectorNormalized:
    @pytest.mark.parametrize(
        ('coordinates', 'expected_coordinates'),
        [
            ((1.0,), (1.0,)),
            ((3.0, 4.0), (0.6, 0.8)),
            ((0.0, 3.0, 4.0), (0.0, 0.6, 0.8)),
            ((2.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_normalized_non_zero_vectors(
        self,
        coordinates: tuple[float, ...],
        expected_coordinates: tuple[float, ...],
    ) -> None:
        vector = Vector(coordinates)

        normalized = vector.normalized()

        assert normalized == Vector(expected_coordinates)
        assert normalized.length == pytest.approx(1.0)

    @pytest.mark.parametrize(
        'coordinates',
        [
            (0.0,),
            (0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
        ],
        ids=['1d', '2d', '3d', '4d'],
    )
    def test_normalized_zero_vector_returns_self(
        self,
        coordinates: tuple[float, ...],
    ) -> None:
        vector = Vector(coordinates)

        assert vector.normalized() == vector
