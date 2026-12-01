import pytest

from dataclasses import replace
from datetime import datetime, timedelta, timezone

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
    ReplaySettings
)

from scripts.benchmark_execution import (
    compare_case,
    generate_requests
)

from openquant.market.windows import (
    NY_AM,
    WindowHistory
)


START = datetime(
    2025, 3, 19, 13, 30,
    tzinfo=timezone.utc
)

SYMBOL = "NQM5"

DEADLINE = START + timedelta(seconds=5)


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

        market_symbol=SYMBOL,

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

        symbol=SYMBOL,

        interval=BarInterval.SECOND_1,

        open_ticks=opening,

        high_ticks=high,

        low_ticks=low,

        close_ticks=close,

        volume=100
    )


# ==================================================
# Reference agreement
# ==================================================

def test_winning_execution(config, trade_request):

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(0),

            bar(1, high=80_153)
        ),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.status == "closed"

    assert comparison.strict.trade.net_pnl_cents == 7600


def test_losing_execution(config, trade_request):

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(0),

            bar(1, low=79_900)
        ),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.trade.net_pnl_cents == -5000


def test_short_execution(config, trade_request):

    short_request = replace(
        trade_request,

        direction=TradeDirection.SHORT
    )

    comparison = compare_case(
        short_request,

        config,

        (
            bar(0),

            bar(1, low=79_847)
        ),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.trade.net_pnl_cents == 7600


def test_adverse_gap(config, trade_request):

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(0),

            bar(3, opening=79_880)
        ),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.trade.net_pnl_cents == -6000

    assert comparison.strict.missing_seconds == 2


def test_transaction_costs(config, trade_request):

    config = replace(
        config,

        costs=ExecutionCosts(
            commission_per_side_cents=75,

            entry_slippage_ticks=1,

            stop_slippage_ticks=1
        )
    )

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(0),

            bar(1, low=79_901)
        ),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.trade.net_pnl_cents == -5200


# ==================================================
# Unfilled and unresolved executions
# ==================================================

def test_empty_history(config, trade_request):

    comparison = compare_case(
        trade_request,

        config,

        (),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.status == "unfilled"

    assert comparison.strict.trade is None


def test_entry_timeout(config, trade_request):

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(3, high=80_153),
        ),

        DEADLINE,

        ReplaySettings(
            maximum_entry_delay_seconds=1
        )
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.status == "unfilled"

    assert comparison.strict.trade is None


def test_missing_cutoff(config, trade_request):

    comparison = compare_case(
        trade_request,

        config,

        (bar(0),),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.status == "missing_cutoff"

    assert comparison.strict.trade is None

    assert comparison.strict.error is not None


def test_observed_cutoff(config, trade_request):

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(0),

            bar(4, close=80_020)
        ),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.trade.exit_reason is (
        FillReason.SESSION_END
    )

    assert comparison.strict.trade.net_pnl_cents == 1000


@pytest.mark.parametrize(
    "policy,expected",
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
def test_ambiguous_bar_resolution(
    config,

    trade_request,

    policy,

    expected
):

    config = replace(
        config,

        intrabar_policy=policy
    )

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(
                0,

                high=80_153,

                low=79_900
            ),
        ),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.trade.exit_reason is expected


def test_unresolved_intrabar(config, trade_request):

    config = replace(
        config,

        intrabar_policy=IntrabarPolicy.UNRESOLVED
    )

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(
                0,

                high=80_153,

                low=79_900
            ),
        ),

        DEADLINE
    )

    assert comparison.reference_matches

    assert comparison.strict_fast_matches

    assert comparison.strict.status == "ambiguous"

    assert comparison.strict.trade is None


# ==================================================
# Benchmark mismatch detection
# ==================================================

def test_detect_reference_status_mismatch(
    config,

    trade_request
):

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(0, high=80_153),
        ),

        DEADLINE
    )

    corrupted = replace(
        comparison,

        reference_status="unfilled"
    )

    assert not corrupted.reference_matches


def test_detect_financial_state_mismatch(
    config,

    trade_request
):

    comparison = compare_case(
        trade_request,

        config,

        (
            bar(0, high=80_153),
        ),

        DEADLINE
    )

    corrupted = replace(
        comparison,

        fast=replace(
            comparison.fast,

            financial_state=()
        )
    )

    assert not corrupted.strict_fast_matches


# ==================================================
# Benchmark scenario generation
# ==================================================

def test_request_grid():

    window = NY_AM.resolve(
        START.date()
    )

    history = WindowHistory(
        window=window,

        market_symbol=SYMBOL,

        bars=()
    )

    requests = tuple(
        generate_requests(history)
    )

    assert len(requests) == 18

    assert {
        request.direction

        for request in requests

    } == set(TradeDirection)

    assert {
        request.stop_distance_ticks

        for request in requests

    } == {100}

    assert {
        request.target_distance_ticks

        for request in requests

    } == {100, 152, 300}

    assert {
        request.submitted_at

        for request in requests

    } == {
        window.start + timedelta(minutes=1),

        window.start + timedelta(minutes=30),

        window.start + timedelta(minutes=60)
    }

    assert all(
        request.quantity == 1

        for request in requests
    )