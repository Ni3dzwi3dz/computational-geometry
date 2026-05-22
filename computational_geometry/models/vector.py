import math

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import zip_longest


@dataclass(frozen=True, slots=True)
class Vector:
    """A vector in n-dimensional Euclidean space."""

    coordinates: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.coordinates:
            raise ValueError('Vector must have at least one coordinate')

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> 'Vector':
        return cls(coordinates=tuple(values))

    @property
    def dimension(self) -> int:
        return len(self.coordinates)

    def __len__(self) -> int:
        return self.dimension

    def __getitem__(self, index: int) -> float:
        return self.coordinates[index]

    def __iter__(self) -> Iterator[float]:
        return iter(self.coordinates)

    def __add__(self, other: 'Vector') -> 'Vector':
        return self._combine(other, lambda left, right: left + right)

    def __sub__(self, other: 'Vector') -> 'Vector':
        return self._combine(other, lambda left, right: left - right)

    def __mul__(self, scalar: float) -> 'Vector':
        return Vector.from_sequence(coordinate * scalar for coordinate in self.coordinates)

    def __truediv__(self, scalar: float) -> 'Vector':
        return Vector.from_sequence(coordinate / scalar for coordinate in self.coordinates)

    @property
    def length(self) -> float:
        return math.sqrt(sum(coordinate**2 for coordinate in self.coordinates))

    def normalized(self) -> 'Vector':
        vector_length = self.length
        return self / vector_length if vector_length else self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector):
            return False
        return self.coordinates == other.coordinates

    def __hash__(self) -> int:
        return hash(self.coordinates)

    def __repr__(self) -> str:
        return f'Vector({self.coordinates})'

    def _combine(
        self,
        other: 'Vector',
        operation: Callable[[float, float], float],
    ) -> 'Vector':
        return Vector.from_sequence(
            operation(left, right)
            for left, right in zip_longest(
                self.coordinates,
                other.coordinates,
                fillvalue=0,
            )
        )
