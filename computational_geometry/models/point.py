import math

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import zip_longest


@dataclass(frozen=True, slots=True)
class Point:
    """A point in n-dimensional Euclidean space."""

    coordinates: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.coordinates:
            raise ValueError('Point must have at least one coordinate')

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> 'Point':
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

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Point):
            return False
        return self.coordinates == other.coordinates

    def __hash__(self) -> int:
        return hash(self.coordinates)

    def __repr__(self) -> str:
        return f'Point({self.coordinates})'

    def distance_to(self, other: 'Point') -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip_longest(self.coordinates, other.coordinates, fillvalue=0)))
