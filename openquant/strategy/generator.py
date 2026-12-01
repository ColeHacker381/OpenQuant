from ..market import BarInterval

from ..market.windows import WindowHistory

from ..execution import HistoricalOpportunity

from .base import (
    MarketStrategy,
    SignalIntent
)

from .snapshot import iter_market_snapshots


def generate_opportunities(
    history: WindowHistory,
    strategy: MarketStrategy,
    *,
    interval: BarInterval = BarInterval.MINUTE_1
) -> tuple[HistoricalOpportunity, ...]:

    window = history.window

    opportunities = []

    strategy.on_window_start(window)

    for snapshot in iter_market_snapshots(
        history,
        interval
    ):

        # No new entry is possible once the
        # strategy window has ended.

        if snapshot.as_of >= window.end:

            break

        intent = strategy.on_bar(snapshot)

        if intent is None:

            continue

        if not isinstance(intent, SignalIntent):

            raise TypeError(
                "Strategy must return SignalIntent or None"
            )

        opportunities.append(
            HistoricalOpportunity(
                submitted_at=snapshot.as_of,

                exit_deadline=window.end,

                direction=intent.direction,

                stop_distance_ticks=(
                    intent.stop_distance_ticks
                ),

                target_distance_ticks=(
                    intent.target_distance_ticks
                ),

                window=window.name,

                anchored_target=intent.anchored_target
            )
        )

    strategy.on_window_end(window)

    return tuple(opportunities)

def build_strategy_day(
    session,
    specs,
    strategy_factory,
    *,
    interval=BarInterval.MINUTE_1
):

    from ..market import SessionWindow

    from ..market.windows import (
        resolve_schedule,
        window_within_schedule,
        extract_window_history
    )

    from ..execution import HistoricalTradingDay

    full = session.history(
        BarInterval.SECOND_1,

        window=SessionWindow.FULL_SESSION
    )

    segments = session.window_segments(
        SessionWindow.FULL_SESSION
    )

    opportunities = []

    windows = resolve_schedule(
        session.trading_date,
        specs
    )

    for window in windows:

        if not window_within_schedule(
            window,
            segments
        ):

            continue

        history = extract_window_history(
            window,

            session.symbol,

            full.bars
        )

        signals = generate_opportunities(
            history,

            strategy_factory(),

            interval=interval
        )

        opportunities.extend(signals)

    return HistoricalTradingDay(
        trading_date=session.trading_date,

        market_symbol=session.symbol,

        start=session.market_open,

        end=session.market_close,

        candles=full.bars,

        opportunities=tuple(
            sorted(
                opportunities,

                key=lambda item: item.submitted_at
            )
        )
    )