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

from openquant.execution import (
    ExecutionConfig,
    ExecutionCosts,
    TradeRequest,
    TradeDirection,
    FillReason,
    IntrabarPolicy,
    ReplaySettings,
    ReplayStatus,
    replay_trade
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
        quantity=6,
        stop_distance_ticks=100,
        target_distance_ticks=152
    )


def bar(
    offset,
    *,
    opening=80_000,
    high=None,
    low=None,
    close=None,
    symbol="NQM5",
    interval=BarInterval.SECOND_1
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
        interval=interval,
        open_ticks=opening,
        high_ticks=high,
        low_ticks=low,
        close_ticks=close,
        volume=100
    )


def run(
    config,
    trade_request,
    candles,
    **changes
):

    arguments = {
        "config": config,
        "request": trade_request,
        "candles": candles,
        "exit_deadline": START + timedelta(seconds=5)
    }

    arguments.update(changes)

    return replay_trade(**arguments)


# ==================================================
# Configuration validation
# ==================================================

@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5]
)
def test_invalid_target_penetration(value):

    with pytest.raises(ValueError):

        ReplaySettings(
            target_penetration_ticks=value
        )


@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5]
)
def test_invalid_entry_delay(value):

    with pytest.raises(ValueError):

        ReplaySettings(
            maximum_entry_delay_seconds=value
        )


def test_default_replay_settings():

    settings = ReplaySettings()

    assert settings.target_penetration_ticks == 1

    assert settings.maximum_entry_delay_seconds == 10


# ==================================================
# Entry timing
# ==================================================

def test_market_entry(config, trade_request):

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(4)
        )
    )

    assert result.position.entry.price_ticks == 80_000

    assert result.entry_wait_seconds == 0


def test_pre_submission_candle_ignored(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(-1, opening=90_000),
            bar(0),
            bar(4)
        )
    )

    assert result.position.entry.price_ticks == 80_000


def test_midsecond_submission(
    config,
    trade_request
):

    trade_request = replace(
        trade_request,

        submitted_at=START + timedelta(
            milliseconds=500
        )
    )

    result = run(
        config,
        trade_request,
        (
            bar(0, opening=90_000),
            bar(1, opening=80_010),
            bar(4, opening=80_010)
        )
    )

    assert result.position.entry.price_ticks == 80_010

    assert result.position.entry.bar_timestamp == (
        START + timedelta(seconds=1)
    )


def test_missing_entry_second(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(2),
            bar(4)
        )
    )

    assert result.entry_wait_seconds == 2

    assert result.position.entry.bar_timestamp == (
        START + timedelta(seconds=2)
    )


def test_entry_timeout(config, trade_request):

    result = run(
        config,
        trade_request,
        (bar(3),),

        settings=ReplaySettings(
            maximum_entry_delay_seconds=2
        )
    )

    assert result.status is ReplayStatus.ENTRY_TIMEOUT

    assert result.position is None


def test_exact_entry_delay_allowed(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (bar(2), bar(4)),

        settings=ReplaySettings(
            maximum_entry_delay_seconds=2
        )
    )

    assert result.position is not None


def test_no_entry_without_candles(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        ()
    )

    assert result.status is ReplayStatus.NO_ENTRY

    assert result.net_pnl_cents is None


def test_entry_at_deadline_rejected(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (bar(5),)
    )

    assert result.status is ReplayStatus.NO_ENTRY


# ==================================================
# Long execution
# ==================================================

def test_long_take_profit(config, trade_request):

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(1, high=80_153)
        )
    )

    assert result.closed

    assert result.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )

    assert result.trade.exit.price_ticks == 80_152

    assert result.net_pnl_cents == 45_600


def test_long_stop_loss(config, trade_request):

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(1, low=79_900)
        )
    )

    assert result.closed

    assert result.trade.exit_reason is (
        FillReason.STOP_LOSS
    )

    assert result.trade.exit.price_ticks == 79_900

    assert result.net_pnl_cents == -30_000


def test_same_bar_exit(config, trade_request):

    result = run(
        config,
        trade_request,
        (bar(0, high=80_153),)
    )

    assert result.closed

    assert result.trade.elapsed_bar_seconds == 0


# ==================================================
# Short execution
# ==================================================

def test_short_take_profit(
    config,
    trade_request
):

    trade_request = replace(
        trade_request,
        direction=TradeDirection.SHORT
    )

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(1, low=79_847)
        )
    )

    assert result.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )

    assert result.trade.exit.price_ticks == 79_848

    assert result.net_pnl_cents == 45_600


def test_short_stop_loss(
    config,
    trade_request
):

    trade_request = replace(
        trade_request,
        direction=TradeDirection.SHORT
    )

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(1, high=80_100)
        )
    )

    assert result.trade.exit_reason is (
        FillReason.STOP_LOSS
    )

    assert result.trade.exit.price_ticks == 80_100

    assert result.net_pnl_cents == -30_000


# ==================================================
# Limit order assumptions
# ==================================================

def test_target_touch_does_not_fill_by_default(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(0, high=80_152),
            bar(4)
        )
    )

    assert result.trade.exit_reason is (
        FillReason.SESSION_END
    )


def test_touch_based_target_fill(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (bar(0, high=80_152),),

        settings=ReplaySettings(
            target_penetration_ticks=0
        )
    )

    assert result.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )


# ==================================================
# Intrabar ambiguity
# ==================================================

@pytest.mark.parametrize(
    "policy,reason,net",
    [
        (
            IntrabarPolicy.STOP_FIRST,
            FillReason.STOP_LOSS,
            -30_000
        ),
        (
            IntrabarPolicy.TARGET_FIRST,
            FillReason.TAKE_PROFIT,
            45_600
        )
    ]
)
def test_intrabar_resolution(
    config,
    trade_request,
    policy,
    reason,
    net
):

    config = replace(
        config,
        intrabar_policy=policy
    )

    result = run(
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

    assert result.ambiguous

    assert result.trade.exit_reason is reason

    assert result.net_pnl_cents == net


def test_unresolved_ambiguity(
    config,
    trade_request
):

    config = replace(
        config,

        intrabar_policy=(
            IntrabarPolicy.UNRESOLVED
        )
    )

    result = run(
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

    assert result.status is ReplayStatus.AMBIGUOUS

    assert result.ambiguous

    assert result.trade is None

    assert result.net_pnl_cents is None


# ==================================================
# Opening gaps
# ==================================================

def test_adverse_long_gap(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(0),

            bar(
                2,
                opening=79_880,
                high=80_160,
                low=79_870
            )
        )
    )

    assert result.closed

    assert result.gap_stop

    assert not result.ambiguous

    assert result.trade.exit.price_ticks == 79_880

    assert result.net_pnl_cents == -36_000

    assert result.missing_seconds_while_open == 1


def test_adverse_short_gap(
    config,
    trade_request
):

    trade_request = replace(
        trade_request,
        direction=TradeDirection.SHORT
    )

    result = run(
        config,
        trade_request,
        (
            bar(0),

            bar(
                1,
                opening=80_120,
                high=80_130
            )
        )
    )

    assert result.gap_stop

    assert result.net_pnl_cents == -36_000


def test_opening_target_precedes_intrabar_stop(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(0),

            bar(
                1,
                opening=80_160,
                low=79_800
            )
        )
    )

    assert result.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )

    assert not result.ambiguous

    assert result.trade.exit.price_ticks == 80_152


def test_opening_stop_overrides_target_first(
    config,
    trade_request
):

    config = replace(
        config,
        intrabar_policy=IntrabarPolicy.TARGET_FIRST
    )

    result = run(
        config,
        trade_request,
        (
            bar(0),

            bar(
                1,
                opening=79_880,
                high=80_200
            )
        )
    )

    assert result.trade.exit_reason is (
        FillReason.STOP_LOSS
    )

    assert not result.ambiguous


# ==================================================
# Session cutoff and missing data
# ==================================================

def test_session_cutoff(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(0),

            bar(
                4,
                close=80_020
            )
        )
    )

    assert result.trade.exit_reason is (
        FillReason.SESSION_END
    )

    assert result.net_pnl_cents == 6_000


def test_missing_terminal_candle(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(2)
        )
    )

    assert result.status is (
        ReplayStatus.OPEN_AT_DEADLINE
    )

    assert result.position is not None

    assert result.trade is None

    assert result.net_pnl_cents is None

    assert result.missing_seconds_while_open == 3


def test_price_after_deadline_cannot_close_trade(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(2),
            bar(5, high=80_200)
        )
    )

    assert result.status is (
        ReplayStatus.OPEN_AT_DEADLINE
    )


def test_gap_accounting(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(1),
            bar(4)
        )
    )

    assert result.observed_bars == 3

    assert result.missing_seconds_while_open == 2


# ==================================================
# Excursion measurements
# ==================================================

def test_mae_and_mfe(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(
                0,
                high=80_040,
                low=79_980
            ),

            bar(4)
        )
    )

    assert result.maximum_adverse_excursion_ticks == 20

    assert result.maximum_favorable_excursion_ticks == 40

    assert result.mae_cents == 6_000

    assert result.mfe_cents == 12_000


def test_exit_candle_extrema_not_included(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(
                0,
                high=80_050,
                low=79_990
            ),

            bar(
                1,
                opening=80_020,
                high=80_180,
                low=79_950
            )
        )
    )

    assert result.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )

    assert result.maximum_adverse_excursion_ticks == 10

    assert result.maximum_favorable_excursion_ticks == 152


def test_post_exit_candles_ignored(
    config,
    trade_request
):

    result = run(
        config,
        trade_request,
        (
            bar(0, high=80_153),

            bar(
                1,
                high=90_000,
                low=70_000
            )
        )
    )

    assert result.observed_bars == 1

    assert result.maximum_favorable_excursion_ticks == 152

    assert result.maximum_adverse_excursion_ticks == 0


# ==================================================
# Transaction cost integration
# ==================================================

def test_replay_cost_adjusted_stop(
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

    trade_request = replace(
        trade_request,
        quantity=5
    )

    result = run(
        config,
        trade_request,
        (
            bar(0),
            bar(1, low=79_901)
        )
    )

    assert result.position.entry.price_ticks == 80_001

    assert result.position.stop_price_ticks == 79_901

    assert result.trade.exit.price_ticks == 79_900

    assert result.net_pnl_cents == -26_000


# ==================================================
# Input validation
# ==================================================

def test_wrong_contract(config, trade_request):

    with pytest.raises(ValueError):

        run(
            config,
            trade_request,
            (bar(0, symbol="NQU5"),)
        )


def test_duplicate_timestamp(
    config,
    trade_request
):

    with pytest.raises(ValueError):

        run(
            config,
            trade_request,
            (bar(0), bar(0))
        )


def test_unordered_candles(
    config,
    trade_request
):

    with pytest.raises(ValueError):

        run(
            config,
            trade_request,
            (bar(1), bar(0))
        )


def test_minute_candles_rejected(
    config,
    trade_request
):

    with pytest.raises(ValueError):

        run(
            config,
            trade_request,
            (
                bar(
                    0,
                    interval=BarInterval.MINUTE_1
                ),
            )
        )


def test_invalid_deadline(
    config,
    trade_request
):

    with pytest.raises(ValueError):

        run(
            config,
            trade_request,
            (bar(0),),

            exit_deadline=START
        )