from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

from ..market.instruments import require_integer

from ..market.models import normalize_timestamp

from .enums import (
    TradeDirection,
    OrderSide,
    FillReason
)

class EntryRejection(str, Enum):

    TARGET_REACHED = "target_reached"

    TARGET_TOO_SMALL = "target_too_small"

    REWARD_RISK_TOO_LOW = "reward_risk_too_low"


@dataclass(frozen=True)
class AnchoredTarget:

    price_ticks: int

    minimum_target_ticks: int = 1

    minimum_reward_risk_bps: int = 0

    def __post_init__(self):

        require_integer(
            self.price_ticks,
            "Target price",
            1
        )

        require_integer(
            self.minimum_target_ticks,
            "Minimum target distance",
            1
        )

        require_integer(
            self.minimum_reward_risk_bps,
            "Minimum reward/risk",
            0
        )

    def distance_ticks(
        self,
        direction: TradeDirection,
        entry_price_ticks: int
    ) -> int:

        return direction.sign * (
            self.price_ticks - entry_price_ticks
        )

    def rejection(
        self,
        direction: TradeDirection,
        entry_price_ticks: int,
        stop_distance_ticks: int
    ) -> EntryRejection | None:

        distance = self.distance_ticks(
            direction,
            entry_price_ticks
        )

        if distance <= 0:
            return EntryRejection.TARGET_REACHED

        if distance < self.minimum_target_ticks:
            return EntryRejection.TARGET_TOO_SMALL

        if (
            distance * 10_000
            < stop_distance_ticks
            * self.minimum_reward_risk_bps
        ):
            return EntryRejection.REWARD_RISK_TOO_LOW

        return None

@dataclass(frozen=True)
class TradeRequest:

    submitted_at: datetime

    market_symbol: str

    direction: TradeDirection

    quantity: int

    stop_distance_ticks: int

    target_distance_ticks: int

    anchored_target: AnchoredTarget | None = None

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

        if (
            self.anchored_target is not None
            and not isinstance(
                self.anchored_target,
                AnchoredTarget
            )
        ):
            raise TypeError("Invalid anchored target")

    def entry_rejection(
        self,
        entry_price_ticks: int
    ) -> EntryRejection | None:

        if self.anchored_target is None:
            return None

        return self.anchored_target.rejection(
            self.direction,
            entry_price_ticks,
            self.stop_distance_ticks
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