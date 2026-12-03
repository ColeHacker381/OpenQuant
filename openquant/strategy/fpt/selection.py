from dataclasses import dataclass

from .context import MarketRegime
from .setups import FPTSetup


@dataclass(frozen=True)
class SetupFilter:

    regime: MarketRegime | None = None

    minimum_fair_ticks: int = 0

    maximum_fair_ticks: int | None = None

    def __post_init__(self):

        if self.regime not in (
            None,
            MarketRegime.CONTINUATION,
            MarketRegime.REVERSION
        ):

            raise ValueError("Invalid selected regime")

        if (
            type(self.minimum_fair_ticks) is not int

            or self.minimum_fair_ticks < 0
        ):

            raise ValueError("Invalid minimum fair distance")

        if self.maximum_fair_ticks is not None:

            if (
                type(self.maximum_fair_ticks) is not int

                or self.maximum_fair_ticks
                <= self.minimum_fair_ticks
            ):

                raise ValueError(
                    "Invalid maximum fair distance"
                )

    def rejection(self, setup: FPTSetup) -> str | None:

        if not isinstance(setup, FPTSetup):

            raise TypeError("Expected FPTSetup")

        if (
            self.regime is not None

            and setup.regime is not self.regime
        ):

            return "regime_filtered"

        # Fair-value distance filtering applies
        # only to reversion setups.

        if setup.regime is MarketRegime.REVERSION:

            distance = setup.toward_fair_ticks

            if distance < self.minimum_fair_ticks:

                return "fair_distance_below_minimum"

            if (
                self.maximum_fair_ticks is not None

                and distance >= self.maximum_fair_ticks
            ):

                return "fair_distance_at_or_above_maximum"

        return None

    def accepts(self, setup: FPTSetup) -> bool:

        return self.rejection(setup) is None