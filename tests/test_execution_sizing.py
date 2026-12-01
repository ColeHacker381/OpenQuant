import pytest

from dataclasses import replace
from datetime import datetime, timezone, timedelta

from openquant.market import NQ, MNQ

from openquant.propfirm.ruleset import TradingRules

from openquant.execution import (
    ExecutionConfig,
    ExecutionCosts,
    OrderSide,
    TradeDirection,
    FillReason,
    TradeRequest,
    Position,
    ClosedTrade,
    RiskMode,
    calculate_contract_risk,
    size_position,
    contract_limit_for,
    create_fill
)


START = datetime(
    2025, 3, 19, 13, 31,
    tzinfo=timezone.utc
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def costs():

    return ExecutionCosts(
        commission_per_side_cents=75,

        entry_slippage_ticks=1,

        stop_slippage_ticks=1,

        market_exit_slippage_ticks=2
    )


@pytest.fixture
def config(costs):

    return ExecutionConfig(
        market_instrument=NQ,

        execution_instrument=MNQ,

        allow_price_proxy=True,

        costs=costs
    )


def size(config, **changes):

    arguments = {
        "stop_distance_ticks": 100,

        "risk_budget_cents": 30_000
    }

    arguments.update(changes)

    return size_position(
        config,
        **arguments
    )


# ==================================================
# Cost configuration
# ==================================================

def test_default_costs():

    costs = ExecutionConfig().costs

    assert costs == ExecutionCosts()

    assert costs.commission_cents(6) == 0


@pytest.mark.parametrize(
    "field",
    [
        "commission_per_side_cents",
        "entry_slippage_ticks",
        "stop_slippage_ticks",
        "market_exit_slippage_ticks"
    ]
)
@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5]
)
def test_invalid_cost_configuration(
    field,
    value
):

    with pytest.raises(ValueError):

        ExecutionCosts(
            **{field: value}
        )


def test_invalid_config_costs():

    with pytest.raises(TypeError):

        ExecutionConfig(
            costs=None
        )


def test_single_side_commission(costs):

    assert costs.commission_cents(6) == 450


def test_round_trip_commission(costs):

    assert (
        costs.round_trip_commission_cents(6)
        == 900
    )


@pytest.mark.parametrize(
    "quantity",
    [0, -1, True, 1.5]
)
def test_invalid_commission_quantity(
    costs,
    quantity
):

    with pytest.raises(ValueError):

        costs.commission_cents(quantity)


# ==================================================
# Slippage
# ==================================================

@pytest.mark.parametrize(
    "side,expected",
    [
        (OrderSide.BUY, 80_001),

        (OrderSide.SELL, 79_999)
    ]
)
def test_entry_slippage(
    costs,
    side,
    expected
):

    assert costs.fill_price_ticks(
        80_000,

        side,

        FillReason.ENTRY
    ) == expected


@pytest.mark.parametrize(
    "side,expected",
    [
        (OrderSide.BUY, 80_001),

        (OrderSide.SELL, 79_999)
    ]
)
def test_stop_slippage(
    costs,
    side,
    expected
):

    assert costs.fill_price_ticks(
        80_000,

        side,

        FillReason.STOP_LOSS
    ) == expected


@pytest.mark.parametrize(
    "side",
    [OrderSide.BUY, OrderSide.SELL]
)
def test_take_profit_limit_price(
    costs,
    side
):

    assert costs.fill_price_ticks(
        80_000,

        side,

        FillReason.TAKE_PROFIT
    ) == 80_000


@pytest.mark.parametrize(
    "reason",
    [
        FillReason.SESSION_END,

        FillReason.STRATEGY_EXIT,

        FillReason.ACCOUNT_LIQUIDATION
    ]
)
def test_market_exit_slippage(
    costs,
    reason
):

    assert costs.fill_price_ticks(
        80_000,

        OrderSide.BUY,

        reason
    ) == 80_002

    assert costs.fill_price_ticks(
        80_000,

        OrderSide.SELL,

        reason
    ) == 79_998


def test_invalid_slippage_reason(costs):

    with pytest.raises(TypeError):

        costs.slippage_ticks("entry")


def test_invalid_slippage_side(costs):

    with pytest.raises(TypeError):

        costs.fill_price_ticks(
            80_000,

            "buy",

            FillReason.ENTRY
        )


def test_nonpositive_fill_price(costs):

    with pytest.raises(
        ValueError,
        match="Nonpositive"
    ):

        costs.fill_price_ticks(
            1,

            OrderSide.SELL,

            FillReason.ENTRY
        )


# ==================================================
# Per-contract risk
# ==================================================

def test_mnq_contract_risk(config):

    risk = calculate_contract_risk(
        config,
        100
    )

    assert risk.gross_stop_cents == 5_000

    assert risk.stop_slippage_cents == 50

    assert (
        risk.round_trip_commission_cents
        == 150
    )

    assert risk.all_in_cents == 5_200


def test_nq_contract_risk(costs):

    config = ExecutionConfig(
        costs=costs
    )

    risk = calculate_contract_risk(
        config,
        100
    )

    assert risk.gross_stop_cents == 50_000

    assert risk.stop_slippage_cents == 500

    assert risk.all_in_cents == 50_650


def test_entry_slippage_not_double_counted(config):

    original = calculate_contract_risk(
        config,
        100
    )

    changed = replace(
        config,

        costs=replace(
            config.costs,

            entry_slippage_ticks=10
        )
    )

    assert calculate_contract_risk(
        changed,
        100
    ) == original


def test_market_exit_slippage_not_stop_risk(config):

    original = calculate_contract_risk(
        config,
        100
    )

    changed = replace(
        config,

        costs=replace(
            config.costs,

            market_exit_slippage_ticks=10
        )
    )

    assert calculate_contract_risk(
        changed,
        100
    ) == original


@pytest.mark.parametrize(
    "distance",
    [0, -1, True, 25.5]
)
def test_invalid_stop_distance(config, distance):

    with pytest.raises(ValueError):

        calculate_contract_risk(
            config,
            distance
        )


# ==================================================
# Position sizing
# ==================================================

def test_all_in_sizing(config):

    result = size(config)

    assert result.quantity == 5

    assert result.gross_risk_cents == 25_000

    assert result.all_in_risk_cents == 26_000

    assert result.unused_budget_cents == 4_000

    assert result.can_trade


def test_gross_sizing(config):

    result = size(
        config,

        risk_mode=RiskMode.GROSS
    )

    assert result.quantity == 6

    assert result.gross_risk_cents == 30_000

    assert result.all_in_risk_cents == 31_200

    assert result.unused_budget_cents == 0


@pytest.mark.parametrize(
    "budget,mode,quantity",
    [
        (30_000, RiskMode.GROSS, 6),

        (30_000, RiskMode.ALL_IN, 5),

        (40_000, RiskMode.GROSS, 8),

        (40_000, RiskMode.ALL_IN, 7)
    ]
)
def test_reference_policy_sizing(
    config,
    budget,
    mode,
    quantity
):

    assert size(
        config,

        risk_budget_cents=budget,

        risk_mode=mode
    ).quantity == quantity


def test_exact_risk_budget(config):

    result = size(
        config,

        risk_budget_cents=5_200
    )

    assert result.quantity == 1

    assert result.unused_budget_cents == 0


def test_one_cent_below_budget(config):

    result = size(
        config,

        risk_budget_cents=5_199
    )

    assert result.quantity == 0

    assert not result.can_trade


def test_zero_risk_budget(config):

    assert size(
        config,

        risk_budget_cents=0
    ).quantity == 0


def test_nq_cannot_fit_small_budget(costs):

    config = ExecutionConfig(
        costs=costs
    )

    assert size(config).quantity == 0


def test_zero_cost_sizing(config):

    config = replace(
        config,

        costs=ExecutionCosts()
    )

    assert size(config).quantity == 6


def test_stop_distance_changes_quantity(config):

    result = size(
        config,

        stop_distance_ticks=200
    )

    assert result.quantity == 2


# ==================================================
# Account contract limits
# ==================================================

def test_contract_limit(config):

    result = size(
        config,

        max_contracts=3
    )

    assert result.quantity == 3

    assert result.all_in_risk_cents == 15_600

    assert result.limiting_factors == (
        "contract_limit",
    )


def test_zero_contract_limit(config):

    assert size(
        config,

        max_contracts=0
    ).quantity == 0


def test_large_contract_limit(config):

    assert size(
        config,

        max_contracts=20
    ).quantity == 5


def test_micro_contract_limit(config):

    rules = TradingRules(
        max_mini_contracts=2,

        max_micro_contracts=20
    )

    assert contract_limit_for(
        config,
        rules
    ) == 20


def test_mini_contract_limit():

    rules = TradingRules(
        max_mini_contracts=2,

        max_micro_contracts=20
    )

    assert contract_limit_for(
        ExecutionConfig(),
        rules
    ) == 2


def test_optional_contract_limit(config):

    assert contract_limit_for(
        config,
        None
    ) is None


# ==================================================
# Drawdown-aware sizing
# ==================================================

def test_drawdown_limit(config):

    result = size(
        config,

        loss_distance_cents=25_000
    )

    assert result.quantity == 4

    assert result.loss_distance_quantity == 4

    assert result.limiting_factors == (
        "loss_distance",
    )


def test_exact_drawdown_boundary(config):

    # The default one-cent reserve prevents
    # the estimated stop from touching the floor.

    result = size(
        config,

        loss_distance_cents=5_200
    )

    assert result.quantity == 0


def test_one_cent_above_drawdown_boundary(config):

    result = size(
        config,

        loss_distance_cents=5_201
    )

    assert result.quantity == 1


def test_zero_reserve_allows_boundary(config):

    result = size(
        config,

        loss_distance_cents=5_200,

        reserve_cents=0
    )

    assert result.quantity == 1


def test_explicit_drawdown_reserve(config):

    result = size(
        config,

        loss_distance_cents=30_000,

        reserve_cents=10_000
    )

    assert result.quantity == 3


def test_reserve_exceeds_remaining_distance(config):

    result = size(
        config,

        loss_distance_cents=5_000,

        reserve_cents=10_000
    )

    assert result.quantity == 0


def test_zero_remaining_drawdown(config):

    assert size(
        config,

        loss_distance_cents=0
    ).quantity == 0


def test_gross_mode_still_accounts_for_drawdown_costs(
    config
):

    result = size(
        config,

        risk_mode=RiskMode.GROSS,

        loss_distance_cents=30_000
    )

    # Gross budget permits six contracts,
    # but the modeled loss boundary only permits five.

    assert result.budget_quantity == 6

    assert result.quantity == 5


def test_multiple_constraints(config):

    result = size(
        config,

        max_contracts=4,

        loss_distance_cents=16_000
    )

    assert result.quantity == 3


def test_equal_limiting_factors(config):

    result = size(
        config,

        max_contracts=5
    )

    assert result.limiting_factors == (
        "risk_budget",

        "contract_limit"
    )


# ==================================================
# Sizing input validation
# ==================================================

@pytest.mark.parametrize(
    "field",
    [
        "risk_budget_cents",

        "max_contracts",

        "loss_distance_cents",

        "reserve_cents"
    ]
)
@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5]
)
def test_invalid_sizing_input(
    config,
    field,
    value
):

    with pytest.raises(ValueError):

        size(
            config,

            **{field: value}
        )


def test_invalid_risk_mode(config):

    with pytest.raises(TypeError):

        size(
            config,

            risk_mode="gross"
        )


# ==================================================
# Fill factory
# ==================================================

def test_entry_fill_factory(config):

    fill = create_fill(
        config,

        bar_timestamp=START,

        market_symbol="NQM5",

        side=OrderSide.BUY,

        quantity=5,

        reference_price_ticks=80_000,

        reason=FillReason.ENTRY
    )

    assert fill.price_ticks == 80_001

    assert fill.commission_cents == 375

    assert fill.quantity == 5

    assert fill.reason is FillReason.ENTRY

    assert fill.available_at == (
        START + timedelta(seconds=1)
    )


def test_take_profit_fill_factory(config):

    fill = create_fill(
        config,

        bar_timestamp=START,

        market_symbol="NQM5",

        side=OrderSide.SELL,

        quantity=5,

        reference_price_ticks=80_152,

        reason=FillReason.TAKE_PROFIT
    )

    assert fill.price_ticks == 80_152

    assert fill.commission_cents == 375


# ==================================================
# Position / execution integration
# ==================================================

def build_position(
    config,
    direction,
    quantity
):

    order = TradeRequest(
        submitted_at=START,

        market_symbol="NQM5",

        direction=direction,

        quantity=quantity,

        stop_distance_ticks=100,

        target_distance_ticks=152
    )

    entry = create_fill(
        config,

        bar_timestamp=START,

        market_symbol=order.market_symbol,

        side=direction.entry_side,

        quantity=quantity,

        reference_price_ticks=80_000,

        reason=FillReason.ENTRY
    )

    return Position(
        config=config,

        request=order,

        entry=entry
    )


@pytest.mark.parametrize(
    "direction",
    tuple(TradeDirection)
)
def test_realized_stop_matches_sizing(
    config,
    direction
):

    sizing = size(config)

    position = build_position(
        config,

        direction,

        sizing.quantity
    )

    exit_fill = create_fill(
        config,

        bar_timestamp=(
            START + timedelta(seconds=10)
        ),

        market_symbol="NQM5",

        side=direction.exit_side,

        quantity=sizing.quantity,

        reference_price_ticks=(
            position.stop_price_ticks
        ),

        reason=FillReason.STOP_LOSS
    )

    trade = ClosedTrade(
        position=position,

        exit=exit_fill
    )

    assert trade.gross_pnl_cents == -25_250

    assert trade.commission_cents == 750

    assert trade.net_pnl_cents == -26_000

    assert (
        -trade.net_pnl_cents
        == sizing.all_in_risk_cents
    )


@pytest.mark.parametrize(
    "direction",
    tuple(TradeDirection)
)
def test_take_profit_economics(
    config,
    direction
):

    position = build_position(
        config,

        direction,

        quantity=5
    )

    exit_fill = create_fill(
        config,

        bar_timestamp=(
            START + timedelta(seconds=10)
        ),

        market_symbol="NQM5",

        side=direction.exit_side,

        quantity=5,

        reference_price_ticks=(
            position.target_price_ticks
        ),

        reason=FillReason.TAKE_PROFIT
    )

    trade = ClosedTrade(
        position=position,

        exit=exit_fill
    )

    assert trade.gross_pnl_cents == 38_000

    assert trade.commission_cents == 750

    assert trade.net_pnl_cents == 37_250


@pytest.mark.parametrize(
    "direction",
    tuple(TradeDirection)
)
def test_gap_can_exceed_estimated_risk(
    config,
    direction
):

    sizing = size(config)

    position = build_position(
        config,

        direction,

        sizing.quantity
    )

    # Assume the execution engine identified
    # a 20-tick adverse gap beyond the stop.

    gap_price = (
        position.stop_price_ticks

        - direction.sign * 20
    )

    exit_fill = create_fill(
        config,

        bar_timestamp=(
            START + timedelta(seconds=10)
        ),

        market_symbol="NQM5",

        side=direction.exit_side,

        quantity=sizing.quantity,

        reference_price_ticks=gap_price,

        reason=FillReason.STOP_LOSS
    )

    trade = ClosedTrade(
        position=position,

        exit=exit_fill
    )

    assert trade.net_pnl_cents == -31_000

    assert (
        -trade.net_pnl_cents
        > sizing.all_in_risk_cents
    )