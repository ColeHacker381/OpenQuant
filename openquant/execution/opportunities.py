from dataclasses import dataclass
from datetime import date, datetime

from ..market.instruments import require_integer
from ..market.models import OHLCVBar, normalize_timestamp
from .orders import AnchoredTarget

from .enums import TradeDirection
from .replay import validate_candles


@dataclass(frozen=True)
class HistoricalOpportunity:

    submitted_at: datetime
    exit_deadline: datetime

    direction: TradeDirection

    stop_distance_ticks: int
    target_distance_ticks: int

    window: str = "ny_am"
    during_news: bool = False

    anchored_target: AnchoredTarget | None = None

    def __post_init__(self):

        for name in ("submitted_at", "exit_deadline"):

            object.__setattr__(
                self,
                name,
                normalize_timestamp(getattr(self, name))
            )

        if self.exit_deadline <= self.submitted_at:

            raise ValueError(
                "Deadline must follow submission"
            )

        if self.exit_deadline.microsecond != 0:

            raise ValueError(
                "Deadline must be second-aligned"
            )

        if not isinstance(self.direction, TradeDirection):

            raise TypeError("Invalid trade direction")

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

        if not isinstance(self.window, str) or not self.window.strip():

            raise ValueError("Invalid strategy window")

        if type(self.during_news) is not bool:

            raise TypeError("Invalid news flag")

        if (
            self.anchored_target is not None
            and not isinstance(
                self.anchored_target,
                AnchoredTarget
            )
        ):
            raise TypeError("Invalid anchored target")


@dataclass(frozen=True)
class HistoricalTradingDay:

    trading_date: date
    market_symbol: str

    start: datetime
    end: datetime

    candles: tuple[OHLCVBar, ...]

    opportunities: tuple[HistoricalOpportunity, ...]

    def __post_init__(self):

        if type(self.trading_date) is not date:

            raise TypeError("Expected trading date")

        if not isinstance(self.market_symbol, str) or not self.market_symbol.strip():

            raise ValueError("Invalid market symbol")

        for name in ("start", "end"):

            object.__setattr__(
                self,
                name,
                normalize_timestamp(getattr(self, name))
            )

        if self.end <= self.start:

            raise ValueError("Invalid trading day boundaries")

        object.__setattr__(
            self,
            "candles",
            tuple(self.candles)
        )

        object.__setattr__(
            self,
            "opportunities",
            tuple(self.opportunities)
        )

        validate_candles(
            self.candles,
            self.market_symbol
        )

        for bar in self.candles:

            if not (
                self.start <= bar.timestamp
                and bar.end_timestamp <= self.end
            ):

                raise ValueError(
                    "Candle outside trading day"
                )

        previous = None

        for opportunity in self.opportunities:

            if not isinstance(
                opportunity,
                HistoricalOpportunity
            ):

                raise TypeError("Invalid opportunity")

            if not (
                self.start <= opportunity.submitted_at
                < opportunity.exit_deadline <= self.end
            ):

                raise ValueError(
                    "Opportunity outside trading day"
                )

            if (
                previous is not None
                and opportunity.submitted_at < previous
            ):

                raise ValueError(
                    "Opportunities must be chronological"
                )

            previous = opportunity.submitted_at