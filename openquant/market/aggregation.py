from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby

from .models import (
    OHLCVBar,
    BarInterval,
    normalize_timestamp
)


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

SECOND = timedelta(seconds=1)


@dataclass(frozen=True)
class CandleSeries:

    interval: BarInterval

    bars: tuple[OHLCVBar, ...]

    observed_seconds: tuple[int, ...]

    def __len__(self):
        return len(self.bars)

    def __iter__(self):
        return iter(self.bars)

    def through(
        self,
        as_of: datetime
    ) -> "CandleSeries":

        as_of = normalize_timestamp(as_of)

        count = bisect_right(
            self.bars,
            as_of,
            key=lambda bar: bar.end_timestamp
        )

        return CandleSeries(
            interval=self.interval,
            bars=self.bars[:count],
            observed_seconds=self.observed_seconds[:count]
        )

    @property
    def total_volume(self) -> int:

        return sum(
            bar.volume
            for bar in self.bars
        )


def floor_timestamp(
    timestamp: datetime,
    interval: BarInterval
) -> datetime:

    timestamp = normalize_timestamp(timestamp)

    duration = interval.duration

    buckets = (timestamp - EPOCH) // duration

    return EPOCH + buckets * duration


def aggregate_candles(
    source: tuple[OHLCVBar, ...],
    interval: BarInterval,
    *,
    segments: tuple[
        tuple[datetime, datetime], ...
    ]
) -> CandleSeries:

    if not isinstance(interval, BarInterval):

        raise TypeError("Invalid bar interval")

    previous = None

    symbol = source[0].symbol if source else None

    for bar in source:

        if bar.interval is not BarInterval.SECOND_1:

            raise ValueError(
                "Expected one-second source candles"
            )

        if bar.symbol != symbol:

            raise ValueError(
                "Cannot aggregate different contracts"
            )

        if (
            previous is not None
            and bar.timestamp <= previous
        ):

            raise ValueError(
                "Source candles must be strictly ordered"
            )

        if not any(
            start <= bar.timestamp
            and bar.end_timestamp <= end
            for start, end in segments
        ):

            raise ValueError(
                "Source candle outside requested segments"
            )

        previous = bar.timestamp

    if interval is BarInterval.SECOND_1:

        return CandleSeries(
            interval=interval,
            bars=source,
            observed_seconds=(1,) * len(source)
        )

    aggregated = []
    observed = []

    for timestamp, group in groupby(
        source,
        key=lambda bar: floor_timestamp(
            bar.timestamp,
            interval
        )
    ):

        end = timestamp + interval.duration

        # Only retain complete time buckets within
        # a single scheduled segment.

        if not any(
            start <= timestamp and end <= stop
            for start, stop in segments
        ):

            continue

        candles = tuple(group)

        aggregated.append(
            OHLCVBar(
                timestamp=timestamp,

                symbol=symbol,

                interval=interval,

                open_ticks=candles[0].open_ticks,

                high_ticks=max(
                    bar.high_ticks
                    for bar in candles
                ),

                low_ticks=min(
                    bar.low_ticks
                    for bar in candles
                ),

                close_ticks=candles[-1].close_ticks,

                volume=sum(
                    bar.volume
                    for bar in candles
                )
            )
        )

        observed.append(len(candles))

    return CandleSeries(
        interval=interval,
        bars=tuple(aggregated),
        observed_seconds=tuple(observed)
    )

@dataclass(frozen=True)
class CandleGap:

    start: datetime

    end: datetime

    @property
    def missing_seconds(self) -> int:

        return (self.end - self.start) // SECOND


@dataclass(frozen=True)
class CoverageReport:

    expected_seconds: int

    observed_seconds: int

    missing_seconds: int

    gap_count: int

    longest_gap: CandleGap | None

    @property
    def coverage_ratio(self) -> float | None:

        if self.expected_seconds == 0:
            return None

        return (
            self.observed_seconds
            / self.expected_seconds
        )


def measure_coverage(
    series: CandleSeries,
    *,
    segments: tuple[
        tuple[datetime, datetime], ...
    ]
) -> CoverageReport:

    if series.interval is not BarInterval.SECOND_1:

        raise ValueError(
            "Coverage requires one-second candles"
        )

    expected = sum(
        (end - start) // SECOND
        for start, end in segments
    )

    gaps = []
    observed = 0

    for start, end in segments:

        cursor = start

        for bar in series.bars:

            if not start <= bar.timestamp < end:
                continue

            if bar.timestamp < cursor:

                raise ValueError(
                    "Overlapping or unordered candles"
                )

            if bar.timestamp > cursor:

                gaps.append(
                    CandleGap(
                        cursor,
                        bar.timestamp
                    )
                )

            observed += 1

            cursor = bar.end_timestamp

        if cursor < end:

            gaps.append(
                CandleGap(cursor, end)
            )

    if observed != len(series.bars):

        raise ValueError(
            "Candles outside coverage segments"
        )

    missing = sum(
        gap.missing_seconds
        for gap in gaps
    )

    if observed + missing != expected:

        raise ValueError(
            "Coverage accounting mismatch"
        )

    longest = max(
        gaps,
        key=lambda gap: gap.missing_seconds,
        default=None
    )

    return CoverageReport(
        expected_seconds=expected,
        observed_seconds=observed,
        missing_seconds=missing,
        gap_count=len(gaps),
        longest_gap=longest
    )

