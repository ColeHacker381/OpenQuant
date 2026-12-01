from dataclasses import dataclass
from datetime import datetime, timedelta

from ..market.instruments import require_integer

from ..market.models import normalize_timestamp

from .enums import (
    TradeDirection,
    OrderSide,
    FillReason
)


@dataclass(frozen=True)
class TradeRequest:

    submitted_at: datetime

    market_symbol: str

    direction: TradeDirection

    quantity: int

    stop_distance_ticks: int

    target_distance_ticks: int

    def __post_init__(self):

        object.__setattr__(
            self,
            "submitted_at",
            normalize_timestamp(
                self.submitted_at
            )
        )

        if (
            not isinstance(self.market_symbol, str)
            or not self.market_symbol.strip()
        ):

            raise ValueError(
                "Invalid market symbol"
            )

        if not isinstance(
            self.direction,
            TradeDirection
        ):

            raise TypeError(
                "Invalid trade direction"
            )

        require_integer(
            self.quantity,
            "Quantity",
            1
        )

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


@dataclass(frozen=True)
class Fill:

    bar_timestamp: datetime

    market_symbol: str

    side: OrderSide

    quantity: int

    price_ticks: int

    reason: FillReason

    commission_cents: int = 0

    def __post_init__(self):

        object.__setattr__(
            self,
            "bar_timestamp",
            normalize_timestamp(
                self.bar_timestamp
            )
        )

        if self.bar_timestamp.microsecond != 0:

            raise ValueError(
                "Fill bar must be second-aligned"
            )

        if (
            not isinstance(self.market_symbol, str)
            or not self.market_symbol.strip()
        ):

            raise ValueError(
                "Invalid market symbol"
            )

        if not isinstance(self.side, OrderSide):

            raise TypeError("Invalid order side")

        if not isinstance(self.reason, FillReason):

            raise TypeError("Invalid fill reason")

        require_integer(
            self.quantity,
            "Quantity",
            1
        )

        require_integer(
            self.price_ticks,
            "Price ticks",
            1
        )

        require_integer(
            self.commission_cents,
            "Commission",
            0
        )

    @property
    def available_at(self) -> datetime:

        return (
            self.bar_timestamp
            + timedelta(seconds=1)
        )