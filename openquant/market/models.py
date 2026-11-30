from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum

from .instruments import require_integer


def normalize_timestamp(timestamp: datetime) -> datetime:
    if not isinstance(timestamp, datetime):
        raise TypeError("Expected datetime")

    if timestamp.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware")

    return timestamp.astimezone(timezone.utc)


def validate_symbol(symbol: str) -> None:
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Invalid symbol")


class BarInterval(int, Enum):
    SECOND_1 = 1
    MINUTE_1 = 60
    MINUTE_5 = 300
    MINUTE_15 = 900
    HOUR_1 = 3600

    @property
    def duration(self) -> timedelta:
        return timedelta(seconds=self.value)


@dataclass(frozen=True)
class TradeTick:
    timestamp: datetime
    symbol: str
    price_ticks: int
    size: int
    sequence: int | None = None

    def __post_init__(self):
        object.__setattr__(
            self,
            "timestamp",
            normalize_timestamp(self.timestamp)
        )

        validate_symbol(self.symbol)

        require_integer(
            self.price_ticks,
            "Price ticks"
        )

        require_integer(
            self.size,
            "Trade size",
            1
        )

        if self.sequence is not None:
            require_integer(
                self.sequence,
                "Sequence",
                0
            )


@dataclass(frozen=True)
class OHLCVBar:
    timestamp: datetime
    symbol: str
    interval: BarInterval

    open_ticks: int
    high_ticks: int
    low_ticks: int
    close_ticks: int

    volume: int

    def __post_init__(self):
        object.__setattr__(
            self,
            "timestamp",
            normalize_timestamp(self.timestamp)
        )

        validate_symbol(self.symbol)

        if not isinstance(self.interval, BarInterval):
            raise TypeError("Invalid bar interval")

        for name in (
            "open_ticks",
            "high_ticks",
            "low_ticks",
            "close_ticks"
        ):
            require_integer(
                getattr(self, name),
                name
            )

        require_integer(self.volume, "Volume", 0)

        if self.high_ticks < self.low_ticks:
            raise ValueError("High is below low")

        if not (
            self.low_ticks
            <= self.open_ticks
            <= self.high_ticks
        ):
            raise ValueError("Open outside bar range")

        if not (
            self.low_ticks
            <= self.close_ticks
            <= self.high_ticks
        ):
            raise ValueError("Close outside bar range")

    @property
    def end_timestamp(self) -> datetime:
        return self.timestamp + self.interval.duration

    @property
    def range_ticks(self) -> int:
        return self.high_ticks - self.low_ticks

    @property
    def body_ticks(self) -> int:
        return abs(self.close_ticks - self.open_ticks)

    @property
    def upper_wick_ticks(self) -> int:
        return self.high_ticks - max(
            self.open_ticks,
            self.close_ticks
        )

    @property
    def lower_wick_ticks(self) -> int:
        return min(
            self.open_ticks,
            self.close_ticks
        ) - self.low_ticks

    @property
    def is_bullish(self) -> bool:
        return self.close_ticks > self.open_ticks

    @property
    def is_bearish(self) -> bool:
        return self.close_ticks < self.open_ticks

    @property
    def is_doji(self) -> bool:
        return self.close_ticks == self.open_ticks