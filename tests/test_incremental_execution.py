import pytest

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from openquant.market import (
    NQ,
    MNQ,
    OHLCVBar,
    BarInterval
)

from openquant.propfirm.ruleset import (
    DrawdownType,
    DailyLossRules,
    BreachAction,
    BalanceReference
)

from openquant.execution import (
    ExecutionConfig,
    ExecutionCosts,
    TradeRequest,
    TradeDirection,
    FillReason,
    IntrabarPolicy,
    ExtremaOrder,
    ReplaySettings,
    ReplayStatus,
    IncrementalExecution,
    IncrementalStatus,
    IncrementalExecutionError,
    replay_trade
)

from openquant.simulation.accounting import (
    assert_accounting_invariants
)

from scripts.demo_account_replay import build_lifecycle


START = datetime(
    2025, 3, 19, 13, 31,
    tzinfo=timezone.utc
)

SYMBOL = "NQM5"


# ==================================================
# Helpers and fixtures
# ==================================================

def bar(
    offset,
    *,
    opening=80_000,
    high=None,
    low=None,
    close=None,
    symbol=SYMBOL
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

        symbol=symbol,

        interval=BarInterval.SECOND_1,

        open_ticks=opening,

        high_ticks=high,

        low_ticks=low,

        close_ticks=close,

        volume=100
    )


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

        market_symbol=SYMBOL,

        direction=TradeDirection.LONG,

        quantity=1,

        stop_distance_ticks=100,

        target_distance_ticks=152
    )


def account(
    drawdown_type=DrawdownType.STATIC,
    amount=1000,
    daily_loss=None
):

    return build_lifecycle(
        START,

        drawdown_type=drawdown_type,

        drawdown_amount=amount,

        daily_loss=daily_loss
    )


def execution(
    config,
    trade_request,
    lifecycle=None,
    **changes
):

    if lifecycle is None:

        lifecycle = account()

    arguments = {
        "exit_deadline": START + timedelta(seconds=5)
    }

    arguments.update(changes)

    return IncrementalExecution(
        lifecycle,

        trade_request,

        config,

        **arguments
    )


# ==================================================
# Initial state and pending orders
# ==================================================

def test_initial_execution_is_pending(
    config,
    trade_request
):

    engine = execution(
        config,
        trade_request
    )

    assert engine.pending

    assert not engine.is_open

    assert not engine.done

    assert engine.position is None

    assert engine.trade is None


def test_pending_order_fills_on_observed_bar(
    config,
    trade_request
):

    engine = execution(
        config,
        trade_request
    )

    engine.on_bar(bar(2))

    assert engine.is_open

    assert engine.entry_wait_seconds == 2

    assert engine.position.entry.price_ticks == 80_000


def test_no_entry_before_deadline(
    config,
    trade_request
):

    engine = execution(
        config,
        trade_request
    )

    engine.advance_to(
        START + timedelta(seconds=5)
    )

    assert engine.done

    assert engine.status is IncrementalStatus.NO_ENTRY

    assert engine.trade is None

    assert engine.lifecycle.account.trade_count == 0


def test_pending_order_timeout(
    config,
    trade_request
):

    engine = execution(
        config,

        trade_request,

        settings=ReplaySettings(
            maximum_entry_delay_seconds=2
        )
    )

    engine.advance_to(
        START + timedelta(seconds=3)
    )

    assert engine.status is (
        IncrementalStatus.ENTRY_TIMEOUT
    )

    assert engine.finished_at == (
        START + timedelta(seconds=3)
    )


def test_last_eligible_entry_is_allowed(
    config,
    trade_request
):

    engine = execution(
        config,

        trade_request,

        settings=ReplaySettings(
            maximum_entry_delay_seconds=2
        )
    )

    engine.on_bar(bar(2))

    assert engine.is_open

    assert engine.entry_wait_seconds == 2


def test_late_candle_does_not_fill_expired_order(
    config,
    trade_request
):

    engine = execution(
        config,

        trade_request,

        settings=ReplaySettings(
            maximum_entry_delay_seconds=1
        )
    )

    engine.on_bar(bar(3))

    assert engine.status is (
        IncrementalStatus.ENTRY_TIMEOUT
    )

    assert engine.position is None


def test_midsecond_submission(
    config,
    trade_request
):

    request = replace(
        trade_request,

        submitted_at=(
            START + timedelta(milliseconds=500)
        )
    )

    engine = execution(config, request)

    engine.on_bar(bar(0))

    assert engine.pending

    engine.on_bar(
        bar(1, opening=80_020)
    )

    assert engine.is_open

    assert engine.position.entry.price_ticks == 80_020


# ==================================================
# Ordinary position execution
# ==================================================

def test_long_take_profit(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    assert engine.is_open

    assert engine.trade is None

    engine.on_bar(
        bar(1, high=80_153)
    )

    assert engine.status is IncrementalStatus.SETTLED

    assert engine.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )

    assert engine.trade.net_pnl_cents == 7600

    assert engine.lifecycle.account.balance_cents == (
        2_507_600
    )


def test_long_stop_loss(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    engine.on_bar(
        bar(1, low=79_900)
    )

    assert engine.trade.exit_reason is (
        FillReason.STOP_LOSS
    )

    assert engine.trade.net_pnl_cents == -5000


def test_short_take_profit(
    config,
    trade_request
):

    request = replace(
        trade_request,

        direction=TradeDirection.SHORT
    )

    engine = execution(config, request)

    engine.on_bar(bar(0))

    engine.on_bar(
        bar(1, low=79_847)
    )

    assert engine.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )

    assert engine.trade.net_pnl_cents == 7600


def test_short_stop_loss(
    config,
    trade_request
):

    request = replace(
        trade_request,

        direction=TradeDirection.SHORT
    )

    engine = execution(config, request)

    engine.on_bar(bar(0))

    engine.on_bar(
        bar(1, high=80_100)
    )

    assert engine.trade.exit_reason is (
        FillReason.STOP_LOSS
    )

    assert engine.trade.net_pnl_cents == -5000


def test_same_second_entry_and_exit(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(
        bar(0, high=80_153)
    )

    assert engine.done

    assert engine.trade.elapsed_bar_seconds == 0


def test_target_touch_requires_penetration(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(
        bar(0, high=80_152)
    )

    assert engine.is_open

    engine.on_bar(
        bar(1, high=80_153)
    )

    assert engine.done


def test_opening_target_precedes_later_stop(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    engine.on_bar(
        bar(
            1,

            opening=80_160,

            low=79_800
        )
    )

    assert engine.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )

    assert engine.trade.exit.price_ticks == 80_152

    assert not engine.ambiguous


# ==================================================
# Costs and gaps
# ==================================================

def test_execution_cost_accounting(
    config,
    trade_request
):

    config = replace(
        config,

        costs=ExecutionCosts(
            commission_per_side_cents=75,
            entry_slippage_ticks=1,
            stop_slippage_ticks=1
        )
    )

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    assert engine.position.entry.price_ticks == 80_001

    assert (
        engine.lifecycle.account.unrealized_pnl_cents
        == -125
    )

    engine.on_bar(
        bar(1, low=79_901)
    )

    assert engine.trade.net_pnl_cents == -5200

    assert engine.lifecycle.account.commissions_cents == 150

    assert engine.lifecycle.account.unrealized_pnl_cents == 0


def test_adverse_gap_stop(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    engine.on_bar(
        bar(3, opening=79_880)
    )

    assert engine.gap_stop

    assert engine.trade.exit.price_ticks == 79_880

    assert engine.trade.net_pnl_cents == -6000

    assert engine.missing_seconds_while_open == 2


def test_no_synthetic_mark_during_gap(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(
        bar(0, close=80_020)
    )

    before = engine.marks_processed

    equity = engine.lifecycle.account.equity_cents

    engine.advance_to(
        START + timedelta(seconds=3)
    )

    assert engine.is_open

    assert engine.marks_processed == before

    assert engine.lifecycle.account.equity_cents == equity


# ==================================================
# Intrabar ordering
# ==================================================

@pytest.mark.parametrize(
    "policy,expected_reason",
    [
        (
            IntrabarPolicy.STOP_FIRST,
            FillReason.STOP_LOSS
        ),

        (
            IntrabarPolicy.TARGET_FIRST,
            FillReason.TAKE_PROFIT
        )
    ]
)
def test_dual_trigger_resolution(
    config,
    trade_request,
    policy,
    expected_reason
):

    config = replace(
        config,
        intrabar_policy=policy
    )

    engine = execution(config, trade_request)

    engine.on_bar(
        bar(
            0,
            high=80_153,
            low=79_900
        )
    )

    assert engine.ambiguous

    assert engine.trade.exit_reason is expected_reason


def test_unresolved_dual_trigger(
    config,
    trade_request
):

    config = replace(
        config,

        intrabar_policy=IntrabarPolicy.UNRESOLVED
    )

    engine = execution(config, trade_request)

    with pytest.raises(
        IncrementalExecutionError,
        match="Unresolved intrabar"
    ):

        engine.on_bar(
            bar(
                0,
                high=80_153,
                low=79_900
            )
        )

    assert engine.status is (
        IncrementalStatus.UNRESOLVED
    )

    assert engine.trade is None


# ==================================================
# Forced liquidation
# ==================================================

def test_intraday_breach_liquidates_immediately(
    config,
    trade_request
):

    lifecycle = account(
        DrawdownType.TRAILING_INTRADAY,
        amount=75
    )

    engine = execution(
        config,
        trade_request,
        lifecycle
    )

    engine.on_bar(
        bar(
            0,

            high=80_120,

            low=79_960,

            close=80_100
        )
    )

    assert engine.status is (
        IncrementalStatus.LIQUIDATED
    )

    assert engine.trade.exit_reason is (
        FillReason.ACCOUNT_LIQUIDATION
    )

    assert engine.trade.net_pnl_cents == -2000

    assert not lifecycle.account.is_active

    assert lifecycle.account.trade_count == 1

    assert lifecycle.account.unrealized_pnl_cents == 0

    assert not lifecycle.account.terminal_liquidation_pending

    assert_accounting_invariants(
        lifecycle.account
    )


def test_adverse_first_order_survives(
    config,
    trade_request
):

    lifecycle = account(
        DrawdownType.TRAILING_INTRADAY,
        amount=75
    )

    engine = execution(
        config,

        trade_request,

        lifecycle,

        extrema_order=ExtremaOrder.ADVERSE_FIRST
    )

    engine.on_bar(
        bar(
            0,

            high=80_120,

            low=79_960,

            close=80_100
        )
    )

    assert engine.is_open

    engine.on_bar(
        bar(
            1,

            opening=80_100,

            high=80_153
        )
    )

    assert engine.trade.net_pnl_cents == 7600

    assert lifecycle.account.is_active


def test_account_risk_priority_at_stop_trigger(
    config,
    trade_request
):

    lifecycle = account(
        DrawdownType.STATIC,
        amount=50
    )

    engine = execution(
        config,
        trade_request,
        lifecycle
    )

    engine.on_bar(bar(0))

    engine.on_bar(
        bar(1, low=79_900)
    )

    # Our new sampled-price priority convention:
    # account breach is processed before the
    # ordinary bracket at the trigger reference.

    assert engine.status is (
        IncrementalStatus.LIQUIDATED
    )

    assert engine.trade.net_pnl_cents == -5000

    assert lifecycle.account.trade_count == 1


def test_daily_loss_lock_allows_position_to_close(
    config,
    trade_request
):

    lifecycle = account(
        daily_loss=DailyLossRules(
            amount=15,

            action=BreachAction.LOCK_SESSION,

            reference=BalanceReference.EQUITY
        )
    )

    engine = execution(
        config,

        trade_request,

        lifecycle,

        extrema_order=ExtremaOrder.ADVERSE_FIRST
    )

    engine.on_bar(
        bar(
            0,

            low=79_960,

            high=80_040
        )
    )

    assert lifecycle.account.session_locked

    assert engine.is_open

    engine.on_bar(
        bar(1, high=80_153)
    )

    assert engine.status is IncrementalStatus.SETTLED

    assert engine.trade.net_pnl_cents == 7600


# ==================================================
# Causality and future-data independence
# ==================================================

def test_future_ambiguity_cannot_prevent_earlier_liquidation(
    config,
    trade_request
):

    config = replace(
        config,

        intrabar_policy=IntrabarPolicy.UNRESOLVED
    )

    first = bar(
        0,

        high=80_120,

        low=79_960,

        close=80_100
    )

    future = bar(
        1,

        high=80_153,

        low=79_900
    )

    lifecycle = account(
        DrawdownType.TRAILING_INTRADAY,
        amount=75
    )

    engine = execution(
        config,
        trade_request,
        lifecycle
    )

    # Only the first candle is supplied.

    engine.on_bar(first)

    assert engine.status is (
        IncrementalStatus.LIQUIDATED
    )

    assert engine.trade.net_pnl_cents == -2000

    # The ordinary retrospective replay would
    # encounter ambiguity in a later candle.

    reference = replay_trade(
        trade_request,

        config,

        (first, future),

        exit_deadline=START + timedelta(seconds=5)
    )

    assert reference.status is ReplayStatus.AMBIGUOUS

    # That future ambiguity cannot alter the
    # earlier incremental account liquidation.

    assert engine.trade.net_pnl_cents == -2000


def test_no_processing_after_settlement(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(
        bar(0, high=80_153)
    )

    balance = engine.lifecycle.account.balance_cents

    with pytest.raises(
        IncrementalExecutionError,
        match="already finished"
    ):

        engine.on_bar(
            bar(1, low=70_000)
        )

    assert engine.lifecycle.account.balance_cents == balance

    assert engine.lifecycle.account.trade_count == 1


def test_trade_result_not_available_while_open(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(
        bar(
            0,
            high=80_120,
            low=79_980
        )
    )

    assert engine.is_open

    assert engine.trade is None

    assert engine.result is None

    assert engine.finished_at is None


# ==================================================
# Cutoff handling
# ==================================================

def test_terminal_candle_settlement(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    engine.on_bar(
        bar(4, close=80_040)
    )

    assert engine.trade.exit_reason is (
        FillReason.SESSION_END
    )

    assert engine.trade.net_pnl_cents == 2000

    assert engine.finished_at == (
        START + timedelta(seconds=5)
    )


def test_missing_terminal_candle_is_unresolved(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    with pytest.raises(
        IncrementalExecutionError,
        match="terminal candle"
    ):

        engine.advance_to(
            START + timedelta(seconds=5)
        )

    assert engine.status is (
        IncrementalStatus.UNRESOLVED
    )

    assert engine.trade is None

    assert engine.missing_seconds_while_open == 4


def test_later_candle_cannot_rescue_missing_cutoff(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    with pytest.raises(
        IncrementalExecutionError,
        match="terminal candle"
    ):

        engine.on_bar(
            bar(5, high=80_153)
        )

    assert engine.trade is None


# ==================================================
# Validation
# ==================================================

def test_duplicate_bar_rejected(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    with pytest.raises(
        IncrementalExecutionError,
        match="chronological"
    ):

        engine.on_bar(bar(0))


def test_clock_cannot_move_backward(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    engine.on_bar(bar(0))

    with pytest.raises(
        IncrementalExecutionError,
        match="backward"
    ):

        engine.advance_to(START)


def test_wrong_contract_rejected(
    config,
    trade_request
):

    engine = execution(config, trade_request)

    with pytest.raises(ValueError):

        engine.on_bar(
            bar(0, symbol="NQU5")
        )


def test_deadline_must_follow_submission(
    config,
    trade_request
):

    with pytest.raises(ValueError):

        execution(
            config,

            trade_request,

            exit_deadline=START
        )


# ==================================================
# Reference replay agreement
# ==================================================

@pytest.mark.parametrize(
    "direction",
    tuple(TradeDirection)
)
@pytest.mark.parametrize(
    "winning",
    (True, False)
)
def test_incremental_matches_ordinary_replay(
    config,
    trade_request,
    direction,
    winning
):

    request = replace(
        trade_request,
        direction=direction
    )

    if direction is TradeDirection.LONG:

        exit_bar = (
            bar(1, high=80_153)

            if winning

            else bar(1, low=79_900)
        )

    else:

        exit_bar = (
            bar(1, low=79_847)

            if winning

            else bar(1, high=80_100)
        )

    candles = (
        bar(0),

        exit_bar
    )

    reference = replay_trade(
        request,

        config,

        candles,

        exit_deadline=START + timedelta(seconds=5)
    )

    engine = execution(config, request)

    for candle in candles:

        engine.on_bar(candle)

        if engine.done:

            break

    assert engine.trade == reference.trade

    assert_accounting_invariants(
        engine.lifecycle.account
    )