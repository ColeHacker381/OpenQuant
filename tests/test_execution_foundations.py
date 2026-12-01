import pytest

from dataclasses import replace

from datetime import (
    datetime,
    timedelta,
    timezone
)

from fractions import Fraction

from openquant.market import NQ, MNQ

from openquant.execution import (
    OrderSide,
    TradeDirection,
    FillReason,
    IntrabarPolicy,
    ExecutionConfig,
    TradeRequest,
    Fill,
    Position,
    ClosedTrade
)

from scripts.demo_execution import build_trade


START = datetime(
    2025, 3, 19, 13, 31,
    tzinfo=timezone.utc
)


# ==================================================
# Fixtures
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


@pytest.fixture
def entry():

    return Fill(
        bar_timestamp=START,
        market_symbol="NQM5",
        side=OrderSide.BUY,
        quantity=6,
        price_ticks=80_000,
        reason=FillReason.ENTRY,
        commission_cents=450
    )


@pytest.fixture
def position(config, trade_request, entry):

    return Position(
        config=config,
        request=trade_request,
        entry=entry
    )


@pytest.fixture
def exit_fill():

    return Fill(
        bar_timestamp=START + timedelta(minutes=5),
        market_symbol="NQM5",
        side=OrderSide.SELL,
        quantity=6,
        price_ticks=80_152,
        reason=FillReason.TAKE_PROFIT,
        commission_cents=450
    )


@pytest.fixture
def trade(position, exit_fill):

    return ClosedTrade(
        position=position,
        exit=exit_fill
    )


# ==================================================
# Direction and order sides
# ==================================================

def test_long_direction():

    direction = TradeDirection.LONG

    assert direction.sign == 1
    assert direction.entry_side is OrderSide.BUY
    assert direction.exit_side is OrderSide.SELL


def test_short_direction():

    direction = TradeDirection.SHORT

    assert direction.sign == -1
    assert direction.entry_side is OrderSide.SELL
    assert direction.exit_side is OrderSide.BUY


def test_opposite_order_sides():

    assert OrderSide.BUY.opposite is OrderSide.SELL

    assert OrderSide.SELL.opposite is OrderSide.BUY


# ==================================================
# Execution configuration
# ==================================================

def test_default_configuration():

    config = ExecutionConfig()

    assert config.market_instrument == NQ

    assert config.execution_instrument == NQ

    assert not config.uses_price_proxy


def test_default_intrabar_policy():

    assert ExecutionConfig().intrabar_policy is (
        IntrabarPolicy.STOP_FIRST
    )


def test_price_proxy_requires_permission():

    with pytest.raises(
        ValueError,
        match="explicit price proxy"
    ):

        ExecutionConfig(
            market_instrument=NQ,
            execution_instrument=MNQ
        )


def test_explicit_price_proxy(config):

    assert config.uses_price_proxy


def test_invalid_proxy_flag():

    with pytest.raises(TypeError):

        ExecutionConfig(
            allow_price_proxy=1
        )


def test_invalid_intrabar_policy():

    with pytest.raises(TypeError):

        ExecutionConfig(
            intrabar_policy="stop_first"
        )


def test_different_tick_sizes_rejected():

    other = replace(
        MNQ,
        tick_size=Fraction(1, 2)
    )

    with pytest.raises(
        ValueError,
        match="tick sizes differ"
    ):

        ExecutionConfig(
            market_instrument=NQ,
            execution_instrument=other,
            allow_price_proxy=True
        )


# ==================================================
# Trade requests
# ==================================================

def test_trade_request(trade_request):

    assert trade_request.quantity == 6

    assert trade_request.stop_distance_ticks == 100

    assert trade_request.target_distance_ticks == 152


@pytest.mark.parametrize(
    "quantity",
    [0, -1, True, 1.5]
)
def test_invalid_quantity(trade_request, quantity):

    with pytest.raises(ValueError):

        replace(
            trade_request,
            quantity=quantity
        )


@pytest.mark.parametrize(
    "field",
    [
        "stop_distance_ticks",
        "target_distance_ticks"
    ]
)
@pytest.mark.parametrize(
    "distance",
    [0, -1, True, 25.5]
)
def test_invalid_distance(
    trade_request,
    field,
    distance
):

    with pytest.raises(ValueError):

        replace(
            trade_request,
            **{field: distance}
        )


def test_naive_submission_timestamp(trade_request):

    with pytest.raises(ValueError):

        replace(
            trade_request,
            submitted_at=START.replace(
                tzinfo=None
            )
        )


def test_request_timestamp_normalized(trade_request):

    local = START.astimezone(
        timezone(timedelta(hours=-4))
    )

    changed = replace(
        trade_request,
        submitted_at=local
    )

    assert changed.submitted_at == START

    assert changed.submitted_at.utcoffset() == (
        timedelta(0)
    )


def test_invalid_direction(trade_request):

    with pytest.raises(TypeError):

        replace(
            trade_request,
            direction="long"
        )


def test_empty_market_symbol(trade_request):

    with pytest.raises(ValueError):

        replace(
            trade_request,
            market_symbol=""
        )


# ==================================================
# Fill validation
# ==================================================

def test_fill_availability(entry):

    assert entry.available_at == (
        START + timedelta(seconds=1)
    )


def test_fill_timestamp_alignment(entry):

    with pytest.raises(
        ValueError,
        match="second-aligned"
    ):

        replace(
            entry,
            bar_timestamp=START + timedelta(
                microseconds=1
            )
        )


@pytest.mark.parametrize(
    "price",
    [0, -1, True, 80_000.5]
)
def test_invalid_fill_price(entry, price):

    with pytest.raises(ValueError):

        replace(
            entry,
            price_ticks=price
        )


@pytest.mark.parametrize(
    "commission",
    [-1, True, 2.5]
)
def test_invalid_commission(entry, commission):

    with pytest.raises(ValueError):

        replace(
            entry,
            commission_cents=commission
        )


def test_zero_commission_allowed(entry):

    changed = replace(
        entry,
        commission_cents=0
    )

    assert changed.commission_cents == 0


def test_invalid_fill_side(entry):

    with pytest.raises(TypeError):

        replace(
            entry,
            side="buy"
        )


def test_invalid_fill_reason(entry):

    with pytest.raises(TypeError):

        replace(
            entry,
            reason="entry"
        )


# ==================================================
# Long and short positions
# ==================================================

def test_long_stop_and_target(position):

    assert position.stop_price_ticks == 79_900

    assert position.target_price_ticks == 80_152


def test_short_stop_and_target(position):

    short = replace(
        position,

        request=replace(
            position.request,
            direction=TradeDirection.SHORT
        ),

        entry=replace(
            position.entry,
            side=OrderSide.SELL
        )
    )

    assert short.stop_price_ticks == 80_100

    assert short.target_price_ticks == 79_848


def test_stop_relative_to_actual_fill(position):

    changed = replace(
        position,

        entry=replace(
            position.entry,
            price_ticks=80_008
        )
    )

    assert changed.stop_price_ticks == 79_908

    assert changed.target_price_ticks == 80_160


def test_initial_risk(position):

    assert position.initial_risk_cents == 30_000


def test_potential_reward(position):

    assert position.potential_reward_cents == 45_600


def test_reward_risk(position):

    assert position.reward_risk == Fraction(38, 25)


def test_nq_monetary_multiplier(position):

    changed = replace(
        position,
        config=ExecutionConfig()
    )

    assert changed.initial_risk_cents == 300_000

    assert changed.potential_reward_cents == 456_000


def test_long_unrealized_profit(position):

    assert position.unrealized_pnl_cents(
        80_040
    ) == 12_000


def test_long_unrealized_loss(position):

    assert position.unrealized_pnl_cents(
        79_960
    ) == -12_000


def test_short_unrealized_profit(position):

    short = replace(
        position,

        request=replace(
            position.request,
            direction=TradeDirection.SHORT
        ),

        entry=replace(
            position.entry,
            side=OrderSide.SELL
        )
    )

    assert short.unrealized_pnl_cents(
        79_960
    ) == 12_000


def test_flat_unrealized_pnl(position):

    assert position.unrealized_pnl_cents(
        position.entry_price_ticks
    ) == 0


# ==================================================
# Position invariants
# ==================================================

def test_entry_before_submission_rejected(position):

    with pytest.raises(
        ValueError,
        match="precedes order submission"
    ):

        replace(
            position,

            entry=replace(
                position.entry,

                bar_timestamp=(
                    START - timedelta(seconds=1)
                )
            )
        )


def test_midsecond_submission_cannot_use_bar_open(
    position
):

    with pytest.raises(
        ValueError,
        match="precedes order submission"
    ):

        replace(
            position,

            request=replace(
                position.request,

                submitted_at=(
                    START
                    + timedelta(milliseconds=500)
                )
            )
        )


def test_entry_quantity_mismatch(position):

    with pytest.raises(
        ValueError,
        match="quantity differs"
    ):

        replace(
            position,

            entry=replace(
                position.entry,
                quantity=5
            )
        )


def test_entry_side_mismatch(position):

    with pytest.raises(
        ValueError,
        match="side differs"
    ):

        replace(
            position,

            entry=replace(
                position.entry,
                side=OrderSide.SELL
            )
        )


def test_entry_contract_mismatch(position):

    with pytest.raises(
        ValueError,
        match="contract differs"
    ):

        replace(
            position,

            entry=replace(
                position.entry,
                market_symbol="NQU5"
            )
        )


def test_wrong_market_instrument(position):

    with pytest.raises(
        ValueError,
        match="Unexpected quarterly"
    ):

        replace(
            position,

            request=replace(
                position.request,
                market_symbol="ESH5"
            ),

            entry=replace(
                position.entry,
                market_symbol="ESH5"
            )
        )


def test_entry_reason_required(position):

    with pytest.raises(
        ValueError,
        match="entry fill"
    ):

        replace(
            position,

            entry=replace(
                position.entry,
                reason=FillReason.STOP_LOSS
            )
        )


def test_nonpositive_stop_rejected(position):

    with pytest.raises(
        ValueError,
        match="protective price"
    ):

        replace(
            position,

            request=replace(
                position.request,
                stop_distance_ticks=80_001
            )
        )


# ==================================================
# Completed trade economics
# ==================================================

def test_gross_profit(trade):

    assert trade.gross_pnl_cents == 45_600


def test_round_trip_commission(trade):

    assert trade.commission_cents == 900


def test_net_profit(trade):

    assert trade.net_pnl_cents == 44_700


def test_gross_return_r(trade):

    assert trade.gross_return_r == Fraction(38, 25)


def test_net_return_r(trade):

    assert trade.net_return_r == Fraction(149, 100)


def test_winning_trade(trade):

    assert trade.winning

    assert not trade.losing

    assert not trade.breakeven


def test_stop_loss_trade(position, exit_fill):

    trade = ClosedTrade(
        position=position,

        exit=replace(
            exit_fill,

            price_ticks=79_900,

            reason=FillReason.STOP_LOSS
        )
    )

    assert trade.gross_pnl_cents == -30_000

    assert trade.net_pnl_cents == -30_900

    assert trade.gross_return_r == -1

    assert trade.net_return_r == Fraction(-103, 100)

    assert trade.losing


def test_price_breakeven_is_net_loss(
    position,
    exit_fill
):

    trade = ClosedTrade(
        position=position,

        exit=replace(
            exit_fill,

            price_ticks=80_000,

            reason=FillReason.STRATEGY_EXIT
        )
    )

    assert trade.gross_pnl_cents == 0

    assert trade.net_pnl_cents == -900

    assert trade.losing

    assert not trade.breakeven


def test_net_breakeven(position, exit_fill):

    trade = ClosedTrade(
        position=position,

        exit=replace(
            exit_fill,

            price_ticks=80_003,

            reason=FillReason.STRATEGY_EXIT
        )
    )

    assert trade.gross_pnl_cents == 900

    assert trade.net_pnl_cents == 0

    assert trade.breakeven


def test_adverse_gap_loss(position, exit_fill):

    trade = ClosedTrade(
        position=position,

        exit=replace(
            exit_fill,

            price_ticks=79_850,

            reason=FillReason.STOP_LOSS
        )
    )

    assert trade.gross_pnl_cents == -45_000

    assert trade.net_pnl_cents == -45_900

    assert trade.gross_return_r == Fraction(-3, 2)


def test_elapsed_bar_seconds(trade):

    assert trade.elapsed_bar_seconds == 300


def test_exit_reason(trade):

    assert trade.exit_reason is FillReason.TAKE_PROFIT


# ==================================================
# Exit invariants
# ==================================================

def test_exit_before_entry(position, exit_fill):

    with pytest.raises(
        ValueError,
        match="Exit precedes entry"
    ):

        ClosedTrade(
            position=position,

            exit=replace(
                exit_fill,

                bar_timestamp=(
                    START - timedelta(seconds=1)
                )
            )
        )


def test_same_second_exit_allowed(
    position,
    exit_fill
):

    trade = ClosedTrade(
        position=position,

        exit=replace(
            exit_fill,
            bar_timestamp=START
        )
    )

    assert trade.elapsed_bar_seconds == 0


def test_wrong_exit_side(position, exit_fill):

    with pytest.raises(
        ValueError,
        match="closing side"
    ):

        ClosedTrade(
            position=position,

            exit=replace(
                exit_fill,
                side=OrderSide.BUY
            )
        )


def test_partial_exit_rejected(position, exit_fill):

    with pytest.raises(
        ValueError,
        match="Partial exits"
    ):

        ClosedTrade(
            position=position,

            exit=replace(
                exit_fill,
                quantity=3
            )
        )


def test_wrong_exit_contract(position, exit_fill):

    with pytest.raises(
        ValueError,
        match="contract differs"
    ):

        ClosedTrade(
            position=position,

            exit=replace(
                exit_fill,
                market_symbol="NQU5"
            )
        )


def test_entry_cannot_close_position(
    position,
    exit_fill
):

    with pytest.raises(
        ValueError,
        match="entry reason"
    ):

        ClosedTrade(
            position=position,

            exit=replace(
                exit_fill,
                reason=FillReason.ENTRY
            )
        )


# ==================================================
# Deterministic integration cases
# ==================================================

@pytest.mark.parametrize(
    "direction",
    [
        TradeDirection.LONG,
        TradeDirection.SHORT
    ]
)
@pytest.mark.parametrize(
    "reason,expected_gross,expected_net",
    [
        (FillReason.TAKE_PROFIT, 45_600, 44_700),

        (FillReason.STOP_LOSS, -30_000, -30_900)
    ]
)
def test_reference_trades(
    direction,
    reason,
    expected_gross,
    expected_net
):

    trade = build_trade(
        direction,
        reason,
        quantity=6
    )

    assert trade.gross_pnl_cents == expected_gross

    assert trade.net_pnl_cents == expected_net

    assert trade.commission_cents == 900

    assert trade.position.config.uses_price_proxy


def test_candidate_134_gross_risk():

    evaluation = build_trade(
        TradeDirection.LONG,
        FillReason.TAKE_PROFIT,
        quantity=6
    )

    funded = build_trade(
        TradeDirection.LONG,
        FillReason.TAKE_PROFIT,
        quantity=8
    )

    assert evaluation.position.initial_risk_cents == (
        30_000
    )

    assert funded.position.initial_risk_cents == (
        40_000
    )