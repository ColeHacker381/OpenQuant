from datetime import datetime, timedelta, timezone

from openquant.market import NQ, MNQ

from openquant.execution import (
    ExecutionConfig,
    ExecutionCosts,
    RiskMode,
    TradeDirection,
    TradeRequest,
    FillReason,
    Position,
    ClosedTrade,
    size_position,
    create_fill
)


def build_config():

    return ExecutionConfig(
        market_instrument=NQ,

        execution_instrument=MNQ,

        allow_price_proxy=True,

        costs=ExecutionCosts(
            commission_per_side_cents=75,
            entry_slippage_ticks=1,
            stop_slippage_ticks=1,
            market_exit_slippage_ticks=1
        )
    )


def print_sizing(name, result):

    print(f"\n{name}")
    print("-" * 72)

    print(f"Mode: {result.risk_mode.value}")

    print(f"Contracts: {result.quantity}")

    print(
        f"Risk budget: "
        f"${result.risk_budget_cents / 100:,.2f}"
    )

    print(
        f"Gross stop risk: "
        f"${result.gross_risk_cents / 100:,.2f}"
    )

    print(
        f"All-in stop risk: "
        f"${result.all_in_risk_cents / 100:,.2f}"
    )

    print(
        f"Unused budget: "
        f"${result.unused_budget_cents / 100:,.2f}"
    )

    print(
        "Limiting factors: "
        + ", ".join(result.limiting_factors)
    )


def demonstrate_fill(config, sizing, direction):

    started = datetime(
        2025, 3, 19, 13, 31,
        tzinfo=timezone.utc
    )

    order = TradeRequest(
        submitted_at=started,

        market_symbol="NQM5",

        direction=direction,

        quantity=sizing.quantity,

        stop_distance_ticks=100,

        target_distance_ticks=152
    )

    entry = create_fill(
        config,

        bar_timestamp=started,

        market_symbol=order.market_symbol,

        side=direction.entry_side,

        quantity=order.quantity,

        reference_price_ticks=80_000,

        reason=FillReason.ENTRY
    )

    position = Position(
        config=config,
        request=order,
        entry=entry
    )

    exit_fill = create_fill(
        config,

        bar_timestamp=(
            started + timedelta(minutes=5)
        ),

        market_symbol=order.market_symbol,

        side=direction.exit_side,

        quantity=order.quantity,

        reference_price_ticks=(
            position.stop_price_ticks
        ),

        reason=FillReason.STOP_LOSS
    )

    trade = ClosedTrade(
        position=position,
        exit=exit_fill
    )

    assert (
        -trade.net_pnl_cents
        == sizing.all_in_risk_cents
    )

    print(f"\n{direction.value.upper()} STOP TEST")

    print(
        f"Entry reference: {80_000 / 4:,.2f}"
    )

    print(
        f"Actual modeled entry: "
        f"{entry.price_ticks / 4:,.2f}"
    )

    print(
        f"Stop level: "
        f"{position.stop_price_ticks / 4:,.2f}"
    )

    print(
        f"Actual modeled stop fill: "
        f"{exit_fill.price_ticks / 4:,.2f}"
    )

    print(
        f"Gross PnL: "
        f"${trade.gross_pnl_cents / 100:,.2f}"
    )

    print(
        f"Total commission: "
        f"${trade.commission_cents / 100:,.2f}"
    )

    print(
        f"Net PnL: "
        f"${trade.net_pnl_cents / 100:,.2f}"
    )

    print("Sizing / realized loss agreement: PASSED")


def main():

    config = build_config()

    print("OPENQUANT POSITION SIZING")
    print("=" * 72)

    print("Execution instrument: MNQ")
    print("Market price source: NQ")
    print("Price proxy: True")
    print("Stop distance: 25 points")
    print("Constructed fills, not historical replay")

    for name, budget in (
        ("Evaluation", 30_000),
        ("Funded", 40_000)
    ):

        for mode in RiskMode:

            result = size_position(
                config,

                stop_distance_ticks=100,

                risk_budget_cents=budget,

                risk_mode=mode,

                max_contracts=20,

                loss_distance_cents=100_000
            )

            print_sizing(name, result)

    constrained = size_position(
        config,

        stop_distance_ticks=100,

        risk_budget_cents=30_000,

        max_contracts=20,

        loss_distance_cents=25_000
    )

    print_sizing(
        "Drawdown-constrained account",
        constrained
    )

    limited = size_position(
        config,

        stop_distance_ticks=100,

        risk_budget_cents=30_000,

        max_contracts=3,

        loss_distance_cents=100_000
    )

    print_sizing(
        "Contract-limited account",
        limited
    )

    reference = size_position(
        config,

        stop_distance_ticks=100,

        risk_budget_cents=30_000
    )

    for direction in TradeDirection:

        demonstrate_fill(
            config,
            reference,
            direction
        )


if __name__ == "__main__":

    main()