from dataclasses import dataclass
from itertools import zip_longest

from computational_geometry.models.point import Point
from computational_geometry.models.vector import Vector


@dataclass
class LineSegment:
    start: Point
    end: Point

    def length(self) -> float:
        return self.start.distance_to(self.end)

    def midpoint(self) -> Point:
        return Point.from_sequence(
            (start + end) / 2
            for start, end in zip_longest(
                self.start.coordinates,
                self.end.coordinates,
                fillvalue=0,
            )
        )

    def as_vector(self) -> Vector:
        return Vector(tuple(self.end.coordinates - self.start.coordinates))