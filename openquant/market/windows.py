from dataclasses import dataclass
from datetime import (
    date,
    datetime,
    time,
    timedelta,
    timezone
)
from zoneinfo import ZoneInfo

from .models import OHLCVBar, BarInterval
from .instruments import require_integer


UTC = timezone.utc
SECOND = timedelta(seconds=1)


def resolve_local_time(
    local_date: date,
    local_time: time,
    timezone_name: str
) -> datetime:

    zone = ZoneInfo(timezone_name)

    naive = datetime.combine(
        local_date,
        local_time
    )

    candidates = set()

    for fold in (0, 1):

        local = naive.replace(
            tzinfo=zone,
            fold=fold
        )

        utc = local.astimezone(UTC)

        roundtrip = utc.astimezone(zone)

        if roundtrip.replace(tzinfo=None) == naive:

            candidates.add(utc)

    if len(candidates) != 1:

        raise ValueError(
            f"Ambiguous or nonexistent local time: "
            f"{naive} in {timezone_name}"
        )

    return candidates.pop()


@dataclass(frozen=True)
class StrategyWindowSpec:

    name: str

    opening_time: time

    duration_minutes: int = 90

    timezone_name: str = "America/New_York"

    day_offset: int = 0

    def __post_init__(self):

        if not isinstance(self.name, str) or not self.name.strip():

            raise ValueError("Invalid window name")

        if not isinstance(self.opening_time, time):

            raise TypeError("Expected opening time")

        if (
            self.opening_time.tzinfo is not None
            or self.opening_time.second != 0
            or self.opening_time.microsecond != 0
        ):

            raise ValueError(
                "Opening time must be a naive "
                "minute-aligned local time"
            )

        require_integer(
            self.duration_minutes,
            "Window duration",
            1
        )

        if type(self.day_offset) is not int:

            raise TypeError("Invalid day offset")

        ZoneInfo(self.timezone_name)

    def resolve(
        self,
        trading_date: date
    ) -> "ResolvedWindow":

        if type(trading_date) is not date:

            raise TypeError("Expected trading date")

        local_date = (
            trading_date
            + timedelta(days=self.day_offset)
        )

        start = resolve_local_time(
            local_date,
            self.opening_time,
            self.timezone_name
        )

        end = start + timedelta(
            minutes=self.duration_minutes
        )

        return ResolvedWindow(
            spec=self,
            trading_date=trading_date,
            start=start,
            end=end
        )


@dataclass(frozen=True)
class ResolvedWindow:

    spec: StrategyWindowSpec

    trading_date: date

    start: datetime

    end: datetime

    @property
    def name(self):

        return self.spec.name

    @property
    def expected_seconds(self):

        return (self.end - self.start) // SECOND

ASIA = StrategyWindowSpec(
    name="asia",
    opening_time=time(20, 0),
    day_offset=-1
)

LONDON = StrategyWindowSpec(
    name="london",
    opening_time=time(3, 0)
)

NY_AM = StrategyWindowSpec(
    name="ny_am",
    opening_time=time(9, 30)
)

NY_PM = StrategyWindowSpec(
    name="ny_pm",
    opening_time=time(13, 30)
)

NY_AM_CONTROL = StrategyWindowSpec(
    name="ny_am_control",
    opening_time=time(9, 30),
    duration_minutes=150
)


FOUR_WINDOW_SCHEDULE = (
    ASIA,
    LONDON,
    NY_AM,
    NY_PM
)

CONTROL_SCHEDULE = (
    NY_AM_CONTROL,
)

def window_within_schedule(
    window: ResolvedWindow,
    segments
) -> bool:

    cursor = window.start

    for start, end in sorted(segments):

        if end <= cursor:

            continue

        if start > cursor:

            return False

        cursor = max(cursor, end)

        if cursor >= window.end:

            return True

    return False


def resolve_schedule(
    trading_date,
    specs
):

    windows = tuple(
        sorted(
            (
                spec.resolve(trading_date)
                for spec in specs
            ),
            key=lambda window: window.start
        )
    )

    names = set()

    previous = None

    for window in windows:

        if window.name in names:

            raise ValueError(
                "Duplicate strategy window name"
            )

        names.add(window.name)

        if (
            previous is not None
            and window.start < previous.end
        ):

            raise ValueError(
                "Overlapping strategy windows"
            )

        previous = window

    return windows

from bisect import bisect_left

from .models import normalize_timestamp

@dataclass(frozen=True)
class WindowHistory:

    window: ResolvedWindow

    market_symbol: str

    bars: tuple[OHLCVBar, ...]

    def __post_init__(self):

        object.__setattr__(
            self,
            "bars",
            tuple(self.bars)
        )

        previous = None

        for bar in self.bars:

            if not isinstance(bar, OHLCVBar):

                raise TypeError("Expected OHLCVBar")

            if bar.interval is not BarInterval.SECOND_1:

                raise ValueError(
                    "Window history requires one-second bars"
                )

            if bar.symbol != self.market_symbol:

                raise ValueError(
                    "Window contract mismatch"
                )

            if not (
                self.window.start <= bar.timestamp
                and bar.end_timestamp <= self.window.end
            ):

                raise ValueError(
                    "Bar outside strategy window"
                )

            if (
                previous is not None
                and bar.timestamp <= previous
            ):

                raise ValueError(
                    "Window bars must be chronological"
                )

            previous = bar.timestamp

    @property
    def observed_seconds(self):

        return len(self.bars)

    @property
    def coverage_ratio(self):

        return (
            self.observed_seconds
            / self.window.expected_seconds
        )

    @property
    def total_volume(self):

        return sum(
            bar.volume
            for bar in self.bars
        )

    @property
    def opening_bar(self):

        if (
            self.bars
            and self.bars[0].timestamp
            == self.window.start
        ):

            return self.bars[0]

        return None

    def fair_price_at(
        self,
        as_of: datetime
    ) -> int | None:

        as_of = normalize_timestamp(as_of)

        opening = self.opening_bar

        if opening is None:

            return None

        if opening.end_timestamp > as_of:

            return None

        return opening.open_ticks


def extract_window_history(
    window,
    market_symbol,
    candles
):

    # Caller supplies the chronologically validated
    # full-session candle sequence.

    source = tuple(candles)

    first = bisect_left(
        source,
        window.start,
        key=lambda bar: bar.timestamp
    )

    last = bisect_left(
        source,
        window.end,
        key=lambda bar: bar.timestamp
    )

    return WindowHistory(
        window=window,

        market_symbol=market_symbol,

        bars=source[first:last]
    )

