from dataclasses import dataclass
from datetime import datetime

from ..market import (
    OHLCVBar,
    BarInterval,
    aggregate_candles
)

from ..market.windows import (
    ResolvedWindow,
    WindowHistory
)


@dataclass(frozen=True)
class MarketSnapshot:

    as_of: datetime

    window: ResolvedWindow

    market_symbol: str

    fair_price_ticks: int | None

    completed_bars: tuple[OHLCVBar, ...]

    @property
    def latest_bar(self) -> OHLCVBar:

        return self.completed_bars[-1]

    @property
    def price_ticks(self) -> int:

        return self.latest_bar.close_ticks

    @property
    def displacement_from_fair_price_ticks(
        self
    ) -> int | None:

        if self.fair_price_ticks is None:

            return None

        return (
            self.price_ticks
            - self.fair_price_ticks
        )

    @property
    def elapsed_seconds(self) -> int:

        return int(
            (
                self.as_of
                - self.window.start
            ).total_seconds()
        )


def iter_market_snapshots(
    history: WindowHistory,
    interval: BarInterval = BarInterval.MINUTE_1
):

    if not isinstance(history, WindowHistory):

        raise TypeError("Invalid window history")

    if interval not in (
        BarInterval.MINUTE_1,
        BarInterval.MINUTE_5,
        BarInterval.MINUTE_15
    ):

        raise ValueError(
            "Unsupported strategy interval"
        )

    window = history.window

    duration = window.expected_seconds

    if duration % interval.value != 0:

        raise ValueError(
            "Interval does not divide window duration"
        )

    # Existing aggregation uses time-aligned buckets.
    # Reject incompatible opening boundaries rather
    # than accidentally discard a partial bucket.

    if int(window.start.timestamp()) % interval.value:

        raise ValueError(
            "Window opening is not interval-aligned"
        )

    if not history.bars:

        return

    series = aggregate_candles(
        history.bars,

        interval,

        segments=(
            (window.start, window.end),
        )
    )

    completed = []

    for bar in series.bars:

        completed.append(bar)

        as_of = bar.end_timestamp

        yield MarketSnapshot(
            as_of=as_of,

            window=window,

            market_symbol=history.market_symbol,

            fair_price_ticks=(
                history.fair_price_at(as_of)
            ),

            completed_bars=tuple(completed)
        )