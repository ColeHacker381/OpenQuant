from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from .enums import FillReason, TradeDirection

from .positions import Position

from .replay import (
    ReplayResult,
    ReplaySettings,
    evaluate_exit,
    replay_trade
)


class ExtremaOrder(str, Enum):

    ADVERSE_FIRST = "adverse_first"

    FAVORABLE_FIRST = "favorable_first"


class EquityPathError(ValueError):

    pass


@dataclass(frozen=True)
class EquityMark:

    timestamp: datetime

    market_price_ticks: int

    gross_unrealized_pnl_cents: int

    entry_commission_cents: int

    @property
    def unrealized_pnl_cents(self) -> int:

        return (
            self.gross_unrealized_pnl_cents
            - self.entry_commission_cents
        )


@dataclass(frozen=True)
class TradeEquityTrace:

    replay: ReplayResult

    extrema_order: ExtremaOrder

    marks: tuple[EquityMark, ...]

    @property
    def trade(self):

        return self.replay.trade


def create_equity_mark(
    position: Position,
    timestamp: datetime,
    price_ticks: int
) -> EquityMark:

    return EquityMark(
        timestamp=timestamp,

        market_price_ticks=price_ticks,

        gross_unrealized_pnl_cents=(
            position.unrealized_pnl_cents(
                price_ticks
            )
        ),

        entry_commission_cents=(
            position.entry.commission_cents
        )
    )


def ordered_extrema(
    position,
    bar,
    order: ExtremaOrder
):

    if not isinstance(order, ExtremaOrder):

        raise TypeError("Invalid extrema order")

    if position.direction is TradeDirection.LONG:

        adverse = bar.low_ticks
        favorable = bar.high_ticks

    else:

        adverse = bar.high_ticks
        favorable = bar.low_ticks

    if order is ExtremaOrder.ADVERSE_FIRST:

        return adverse, favorable

    return favorable, adverse

def exit_bar_marks(
    position,
    bar,
    trade,
    settings,
    order
) -> tuple[int, ...]:

    decision = evaluate_exit(
        position,
        bar,
        settings
    )

    reason = trade.exit_reason

    if reason is FillReason.SESSION_END:

        if (
            decision.reason is not None
            or decision.ambiguous
        ):

            raise EquityPathError(
                "Unexpected bracket trigger "
                "on session exit"
            )

        return (
            bar.open_ticks,

            *ordered_extrema(
                position,
                bar,
                order
            )
        )

    if reason not in (
        FillReason.STOP_LOSS,
        FillReason.TAKE_PROFIT
    ):

        raise EquityPathError(
            "Unsupported replay exit reason"
        )

    if decision.reason is not reason:

        raise EquityPathError(
            "Exit decision differs from replay"
        )

    sign = position.direction.sign

    stop = position.stop_price_ticks

    target_trigger = (
        position.target_price_ticks

        + sign * settings.target_penetration_ticks
    )

    opening_stop = (
        sign * (bar.open_ticks - stop) <= 0
    )

    opening_target = (
        sign * (bar.open_ticks - target_trigger) >= 0
    )

    # If the bracket executes immediately at
    # the observed opening price, settle it
    # directly without including later extrema.

    if opening_stop or opening_target:

        return ()

    # On a dual-trigger candle, preserve the
    # bracket resolution selected by IntrabarPolicy.

    if decision.ambiguous:

        order = (
            ExtremaOrder.ADVERSE_FIRST

            if reason is FillReason.STOP_LOSS

            else ExtremaOrder.FAVORABLE_FIRST
        )

    points = [bar.open_ticks]

    for price in ordered_extrema(
        position,
        bar,
        order
    ):

        stop_crossed = (
            sign * (price - stop) <= 0
        )

        target_crossed = (
            sign * (price - target_trigger) >= 0
        )

        if stop_crossed or target_crossed:

            # The realized fill will represent
            # the trigger and closing costs.

            return tuple(points)

        points.append(price)

    raise EquityPathError(
        "Expected exit trigger was not reached"
    )

def build_trade_equity_trace(
    request,
    config,
    candles,
    *,
    exit_deadline,
    settings: ReplaySettings = ReplaySettings(),
    extrema_order: ExtremaOrder = (
        ExtremaOrder.FAVORABLE_FIRST
    )
) -> TradeEquityTrace:

    if not isinstance(
        extrema_order,
        ExtremaOrder
    ):

        raise TypeError("Invalid extrema order")

    source = tuple(candles)

    replay = replay_trade(
        request=request,

        config=config,

        candles=source,

        exit_deadline=exit_deadline,

        settings=settings
    )

    if not replay.closed:

        raise EquityPathError(
            "Cannot construct a settled trade trace: "
            f"{replay.status.value}"
        )

    trade = replay.trade

    position = trade.position

    entry_time = position.entry.bar_timestamp

    exit_time = trade.exit.bar_timestamp

    marks = []

    def append_mark(timestamp, price):

        mark = create_equity_mark(
            position,
            timestamp,
            price
        )

        # Avoid identical consecutive marks.

        if not marks or marks[-1] != mark:

            marks.append(mark)

    # Reflect the entry commission while the
    # position is open.

    entry_bar = next(
        bar
        for bar in source
        if bar.timestamp == entry_time
    )

    append_mark(
        position.entry.available_at,
        entry_bar.open_ticks
    )
    
    for bar in source:

        if bar.timestamp < entry_time:

            continue

        if bar.timestamp > exit_time:

            break

        if bar.timestamp == exit_time:

            prices = exit_bar_marks(
                position,
                bar,
                trade,
                settings,
                extrema_order
            )

        else:

            prices = (
                bar.open_ticks,

                *ordered_extrema(
                    position,
                    bar,
                    extrema_order
                ),

                bar.close_ticks
            )

        for price in prices:

            append_mark(
                bar.end_timestamp,

                price
            )

    return TradeEquityTrace(
        replay=replay,

        extrema_order=extrema_order,

        marks=tuple(marks)
    )

