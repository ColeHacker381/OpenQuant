from dataclasses import dataclass
from itertools import product
from math import prod, isfinite
from collections.abc import Iterator

ParameterValue = int | float | str | bool | None


@dataclass(frozen=True)
class ParameterAxis:

    name: str

    values: tuple[ParameterValue, ...]

    def __post_init__(self):

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Parameter name cannot be empty")

        if not isinstance(self.values, tuple) or not self.values:
            raise ValueError("Parameter values must be a nonempty tuple")

        for value in self.values:

            if type(value) not in (
                int, float, str, bool, type(None)
            ):
                raise TypeError("Unsupported parameter value")

            if isinstance(value, float) and not isfinite(value):
                raise ValueError("Parameter must be finite")

        identities = {
            (type(value), value)
            for value in self.values
        }

        if len(identities) != len(self.values):
            raise ValueError("Duplicate parameter values")


@dataclass(frozen=True)
class ParameterCandidate:

    candidate_id: int

    parameters: tuple[tuple[str, ParameterValue], ...]

    def as_dict(self) -> dict[str, ParameterValue]:

        return dict(self.parameters)

    def get(self, name: str) -> ParameterValue:

        return self.as_dict()[name]

    def __str__(self) -> str:

        return ", ".join(
            f"{name}={value}"
            for name, value in self.parameters
        )


@dataclass(frozen=True)
class ParameterSpace:

    axes: tuple[ParameterAxis, ...]

    def __post_init__(self):

        if not isinstance(self.axes, tuple):
            raise TypeError("Axes must be a tuple")

        if not self.axes:
            raise ValueError("Parameter space cannot be empty")

        if any(
            not isinstance(axis, ParameterAxis)
            for axis in self.axes
        ):
            raise TypeError("Invalid parameter axis")

        names = [axis.name for axis in self.axes]

        if len(set(names)) != len(names):
            raise ValueError("Duplicate parameter names")

    @property
    def size(self) -> int:

        return prod(
            len(axis.values)
            for axis in self.axes
        )

    def candidates(self) -> Iterator[ParameterCandidate]:

        names = tuple(
            axis.name
            for axis in self.axes
        )

        combinations = product(
            *(axis.values for axis in self.axes)
        )

        for index, values in enumerate(combinations):

            yield ParameterCandidate(
                candidate_id=index,
                parameters=tuple(zip(names, values))
            )

