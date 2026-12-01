import pytest

from dataclasses import replace

from datetime import (
    datetime,
    timedelta,
    timezone
)

from openquant.market import (
    NQ,
    MNQ,
    OHLCVBar,
    BarInterval
)

from openquant.propfirm.ruleset import DrawdownType

from openquant.execution import (
    ExecutionConfig,
    ExecutionCosts,
    TradeRequest,
    TradeDirection,
    IntrabarPolicy,
    FillReason,
    ExtremaOrder,
    EquityPathError,
    AccountReplayStatus,
    AccountReplayError,
    build_trade_equity_trace,
    apply_trade_equity_trace
)

from openquant.execution.equity_path import (
    ordered_extrema
)

from scripts.demo_account_replay import (
    build_lifecycle
)


START = datetime(
    2025, 3, 19, 13, 31,
    tzinfo=timezone.utc
)


# ==================================================
# Fixtures and helpers
# ==================================================

@pytest.fixture
def config():

    return ExecutionConfig(
        market_instrument=NQ,

        execution_instrument=MNQ,

        allow_price_proxy=True
    )


@pytest.fixture
def trade_request():

    return TradeRequest(
        submitted_at=START,

        market_symbol="NQM5",

        direction=TradeDirection.LONG,

        quantity=1,

        stop_distance_ticks=100,

        target_distance_ticks=152
    )


def bar(
    offset,
    *,
    opening=80_000,
    high=None,
    low=None,
    close=None
):

    close = opening if close is None else close

    high = (
        max(opening, close)
        if high is None
        else high
    )

    low = (
        min(opening, close)
        if low is None
        else low
    )

    return OHLCVBar(
        timestamp=START + timedelta(seconds=offset),

        symbol="NQM5",

        interval=BarInterval.SECOND_1,

        open_ticks=opening,

        high_ticks=high,

        low_ticks=low,

        close_ticks=close,

        volume=100
    )


@pytest.fixture
def winning_candles():

    return (
        bar(
            0,

            high=80_120,

            low=79_960,

            close=80_100
        ),

        bar(
            1,

            opening=80_100,

            high=80_153,

            low=80_100,

            close=80_130
        )
    )


def build_trace(
    config,
    trade_request,
    candles,
    **changes
):

    arguments = {
        "exit_deadline": (
            START + timedelta(seconds=5)
        ),

        "extrema_order": (
            ExtremaOrder.FAVORABLE_FIRST
        )
    }

    arguments.update(changes)

    return build_trade_equity_trace(
        trade_request,

        config,

        candles,

        **arguments
    )


def account(
    drawdown_type=DrawdownType.STATIC,
    drawdown_amount=1000
):

    return build_lifecycle(
        START,

        drawdown_type=drawdown_type,

        drawdown_amount=drawdown_amount
    )


# ==================================================
# Basic equity path
# ==================================================

def test_closed_trade_trace(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    assert trace.replay.closed

    assert trace.trade.net_pnl_cents == 7600

    assert trace.marks


def test_mark_timestamp_order(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    timestamps = [
        mark.timestamp
        for mark in trace.marks
    ]

    assert timestamps == sorted(timestamps)


def test_no_marks_before_entry(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,

        (
            bar(-1, opening=90_000),

            *winning_candles
        )
    )

    assert all(
        mark.timestamp
        >= trace.trade.position.entry.available_at

        for mark in trace.marks
    )


def test_no_marks_after_exit(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,

        (
            *winning_candles,

            bar(
                2,

                high=90_000,

                low=70_000
            )
        )
    )

    assert all(
        mark.timestamp
        <= trace.trade.exit.available_at

        for mark in trace.marks
    )

    assert max(
        mark.market_price_ticks

        for mark in trace.marks
    ) < 90_000


def test_long_extrema_order(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    position = trace.trade.position

    candle = winning_candles[0]

    assert ordered_extrema(
        position,
        candle,
        ExtremaOrder.ADVERSE_FIRST
    ) == (79_960, 80_120)

    assert ordered_extrema(
        position,
        candle,
        ExtremaOrder.FAVORABLE_FIRST
    ) == (80_120, 79_960)


def test_short_extrema_order(
    config,
    trade_request
):

    short_request = replace(
        trade_request,

        direction=TradeDirection.SHORT
    )

    candles = (
        bar(
            0,

            high=80_040,

            low=79_880
        ),

        bar(
            1,

            low=79_847
        )
    )

    trace = build_trace(
        config,
        short_request,
        candles
    )

    position = trace.trade.position

    assert ordered_extrema(
        position,
        candles[0],
        ExtremaOrder.ADVERSE_FIRST
    ) == (80_040, 79_880)

    assert ordered_extrema(
        position,
        candles[0],
        ExtremaOrder.FAVORABLE_FIRST
    ) == (79_880, 80_040)


# ==================================================
# Intrabar exit ordering
# ==================================================

def test_favorable_first_omits_later_adverse_extreme(
    config,
    trade_request
):

    trace = build_trace(
        config,
        trade_request,

        (
            bar(
                0,

                high=80_153,

                low=79_950
            ),
        ),

        extrema_order=(
            ExtremaOrder.FAVORABLE_FIRST
        )
    )

    prices = [
        mark.market_price_ticks
        for mark in trace.marks
    ]

    assert 79_950 not in prices

    assert trace.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )


def test_adverse_first_includes_pre_target_extreme(
    config,
    trade_request
):

    trace = build_trace(
        config,
        trade_request,

        (
            bar(
                0,

                high=80_153,

                low=79_950
            ),
        ),

        extrema_order=(
            ExtremaOrder.ADVERSE_FIRST
        )
    )

    prices = [
        mark.market_price_ticks
        for mark in trace.marks
    ]

    assert 79_950 in prices


def test_dual_trigger_preserves_stop_first(
    config,
    trade_request
):

    trace = build_trace(
        config,
        trade_request,

        (
            bar(
                0,

                high=80_153,

                low=79_900
            ),
        ),

        extrema_order=(
            ExtremaOrder.FAVORABLE_FIRST
        )
    )

    assert trace.replay.ambiguous

    assert trace.trade.exit_reason is (
        FillReason.STOP_LOSS
    )

    assert all(
        mark.market_price_ticks != 80_153

        for mark in trace.marks
    )


def test_opening_stop_excludes_later_extrema(
    config,
    trade_request
):

    trace = build_trace(
        config,
        trade_request,

        (
            bar(0),

            bar(
                1,

                opening=79_880,

                high=80_200,

                low=79_870
            )
        )
    )

    assert trace.replay.gap_stop

    assert trace.trade.exit.price_ticks == 79_880

    assert all(
        mark.market_price_ticks != 80_200

        for mark in trace.marks
    )


def test_unresolved_trade_rejected(
    config,
    trade_request
):

    config = replace(
        config,

        intrabar_policy=IntrabarPolicy.UNRESOLVED
    )

    with pytest.raises(
        EquityPathError,
        match="ambiguous"
    ):

        build_trace(
            config,
            trade_request,

            (
                bar(
                    0,

                    high=80_153,

                    low=79_900
                ),
            )
        )


def test_missing_terminal_fill_rejected(
    config,
    trade_request
):

    with pytest.raises(
        EquityPathError,
        match="open_at_deadline"
    ):

        build_trace(
            config,
            trade_request,
            (bar(0),)
        )


# ==================================================
# Commission treatment
# ==================================================

def test_entry_fee_reflected_in_equity(
    config,
    trade_request,
    winning_candles
):

    config = replace(
        config,

        costs=ExecutionCosts(
            commission_per_side_cents=75
        )
    )

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    mark = trace.marks[0]

    assert mark.gross_unrealized_pnl_cents == 0

    assert mark.entry_commission_cents == 75

    assert mark.unrealized_pnl_cents == -75


def test_round_trip_commission_not_double_counted(
    config,
    trade_request,
    winning_candles
):

    config = replace(
        config,

        costs=ExecutionCosts(
            commission_per_side_cents=75
        )
    )

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    lifecycle = account()

    result = apply_trade_equity_trace(
        lifecycle,
        trace
    )

    assert result.settled

    assert lifecycle.account.commissions_cents == 150

    assert lifecycle.account.balance_cents == (
        2_500_000 + 7600 - 150
    )

    assert lifecycle.account.unrealized_pnl_cents == 0

    assert lifecycle.account.trade_count == 1


# ==================================================
# Financial engine integration
# ==================================================

def test_static_drawdown_settlement(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    lifecycle = account(
        DrawdownType.STATIC,

        drawdown_amount=75
    )

    result = apply_trade_equity_trace(
        lifecycle,
        trace
    )

    assert result.status is (
        AccountReplayStatus.SETTLED
    )

    assert lifecycle.account.is_active

    assert lifecycle.account.balance_cents == (
        2_507_600
    )

    assert lifecycle.account.unrealized_pnl_cents == 0

    assert lifecycle.account.trade_count == 1


def test_eod_drawdown_ignores_intraday_peak(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    lifecycle = account(
        DrawdownType.TRAILING_EOD,

        drawdown_amount=75
    )

    initial_floor = (
        lifecycle.account.drawdown_floor_cents
    )

    result = apply_trade_equity_trace(
        lifecycle,
        trace
    )

    assert result.settled

    assert lifecycle.account.is_active

    assert lifecycle.account.drawdown_floor_cents == (
        initial_floor
    )


def test_intraday_favorable_first_breaches(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles,

        extrema_order=(
            ExtremaOrder.FAVORABLE_FIRST
        )
    )

    lifecycle = account(
        DrawdownType.TRAILING_INTRADAY,

        drawdown_amount=75
    )

    result = apply_trade_equity_trace(
        lifecycle,
        trace
    )

    assert result.status is (
        AccountReplayStatus.INTERRUPTED
    )

    assert not lifecycle.account.is_active

    assert lifecycle.account.termination_reason.value == (
        "drawdown"
    )

    assert result.settled_trade is None

    assert result.interruption_mark is not None

    assert lifecycle.account.trade_count == 0

    assert lifecycle.account.high_water_mark_cents == (
        2_506_000
    )

    assert lifecycle.account.drawdown_floor_cents == (
        2_498_500
    )

    assert lifecycle.account.equity_cents == (
        2_498_000
    )


def test_intraday_adverse_first_survives(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles,

        extrema_order=(
            ExtremaOrder.ADVERSE_FIRST
        )
    )

    lifecycle = account(
        DrawdownType.TRAILING_INTRADAY,

        drawdown_amount=75
    )

    result = apply_trade_equity_trace(
        lifecycle,
        trace
    )

    assert result.settled

    assert lifecycle.account.is_active

    assert lifecycle.account.balance_cents == (
        2_507_600
    )


def test_no_events_after_intraday_termination(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    lifecycle = account(
        DrawdownType.TRAILING_INTRADAY,

        drawdown_amount=75
    )

    result = apply_trade_equity_trace(
        lifecycle,
        trace
    )

    assert result.marks_processed < len(trace.marks)

    # Original replay is a winner, but the
    # account must not realize that winner.

    assert trace.trade.winning

    assert lifecycle.account.realized_pnl_cents == 0

    assert lifecycle.account.balance_cents == 2_500_000


def test_breach_on_realized_exit_remains_settled(
    config,
    trade_request
):

    config = replace(
        config,

        costs=ExecutionCosts(
            commission_per_side_cents=75
        )
    )

    trace = build_trace(
        config,
        trade_request,

        (
            bar(0),

            bar(
                1,

                low=79_900
            )
        )
    )

    lifecycle = account(
        DrawdownType.STATIC,

        drawdown_amount=51
    )

    result = apply_trade_equity_trace(
        lifecycle,
        trace
    )

    # Gross loss: $50.
    # Commission: $1.50.
    # Net loss: $51.50.

    assert result.settled

    assert not lifecycle.account.is_active

    assert lifecycle.account.trade_count == 1

    assert lifecycle.account.unrealized_pnl_cents == 0

    assert lifecycle.account.balance_cents == (
        2_500_000 - 5150
    )


def test_terminated_account_cannot_trade_again(
    config,
    trade_request,
    winning_candles
):

    trace = build_trace(
        config,
        trade_request,
        winning_candles
    )

    lifecycle = account(
        DrawdownType.TRAILING_INTRADAY,

        drawdown_amount=75
    )

    apply_trade_equity_trace(
        lifecycle,
        trace
    )

    with pytest.raises(
        AccountReplayError,
        match="not active"
    ):

        apply_trade_equity_trace(
            lifecycle,
            trace
        )