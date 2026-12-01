from dataclasses import dataclass
from typing import Protocol

from ..execution import TradeDirection
from ..execution import TradeDirection, AnchoredTarget

from ..market.instruments import require_integer
from ..market.windows import ResolvedWindow

from .snapshot import MarketSnapshot


@dataclass(frozen=True)
class SignalIntent:

    direction: TradeDirection

    stop_distance_ticks: int

    target_distance_ticks: int

    anchored_target: AnchoredTarget | None = None

    def __post_init__(self):

        if not isinstance(
            self.direction,
            TradeDirection
        ):

            raise TypeError("Invalid signal direction")

        require_integer(
            self.stop_distance_ticks,
            "Stop distance",
            1
        )

        require_integer(
            self.target_distance_ticks,
            "Target distance",
            1
        )

        if (
            self.anchored_target is not None
            and not isinstance(
                self.anchored_target,
                AnchoredTarget
            )
        ):
            raise TypeError("Invalid anchored target")


class MarketStrategy(Protocol):

    def on_window_start(
        self,
        window: ResolvedWindow
    ) -> None:

        ...

    def on_bar(
        self,
        snapshot: MarketSnapshot
    ) -> SignalIntent | None:

        ...

    def on_window_end(
        self,
        window: ResolvedWindow
    ) -> None:

        ...