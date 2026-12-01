from datetime import datetime, timedelta, timezone

from openquant.market import NQ, MNQ

from openquant.execution import (
    ExecutionConfig,
    TradeDirection,
    FillReason,
    TradeRequest,
    Fill,
    Position,
    ClosedTrade
)


def build_trade(
    direction,
    exit_reason,
    quantity
):

    config = ExecutionConfig(
        market_instrument=NQ,

        execution_instrument=MNQ,

        allow_price_proxy=True
    )

    submitted_at = datetime(
        2025, 3, 19, 13, 31,
        tzinfo=timezone.utc
    )

    request = TradeRequest(
        submitted_at=submitted_at,

        market_symbol="NQM5",

        direction=direction,

        quantity=quantity,

        stop_distance_ticks=NQ.price_to_ticks(25),

        target_distance_ticks=NQ.price_to_ticks(38)
    )

    entry = Fill(
        bar_timestamp=submitted_at,

        market_symbol=request.market_symbol,

        side=direction.entry_side,

        quantity=quantity,

        price_ticks=NQ.price_to_ticks(20_000),

        reason=FillReason.ENTRY,

        commission_cents=75 * quantity
    )

    position = Position(
        config=config,
        request=request,
        entry=entry
    )

    exit_price = (
        position.target_price_ticks

        if exit_reason is FillReason.TAKE_PROFIT

        else position.stop_price_ticks
    )

    exit_fill = Fill(
        bar_timestamp=(
            submitted_at + timedelta(minutes=5)
        ),

        market_symbol=request.market_symbol,

        side=direction.exit_side,

        quantity=quantity,

        price_ticks=exit_price,

        reason=exit_reason,

        commission_cents=75 * quantity
    )

    return ClosedTrade(
        position=position,
        exit=exit_fill
    )


def print_trade(trade):

    position = trade.position

    print("\n" + "-" * 72)

    print(
        f"{position.direction.value.upper()} "
        f"| {trade.exit_reason.value.upper()}"
    )

    print(
        f"Execution instrument: "
        f"{position.instrument.symbol}"
    )

    print(
        f"Market contract: "
        f"{position.request.market_symbol}"
    )

    print(
        f"Price proxy: "
        f"{position.config.uses_price_proxy}"
    )

    print(f"Contracts: {position.quantity}")

    print(
        f"Entry: "
        f"{position.entry_price_ticks / 4:,.2f}"
    )

    print(
        f"Stop: "
        f"{position.stop_price_ticks / 4:,.2f}"
    )

    print(
        f"Target: "
        f"{position.target_price_ticks / 4:,.2f}"
    )

    print(
        f"Exit: "
        f"{trade.exit.price_ticks / 4:,.2f}"
    )

    print(
        f"Initial gross risk: "
        f"${position.initial_risk_cents / 100:,.2f}"
    )

    print(
        f"Gross PnL: "
        f"${trade.gross_pnl_cents / 100:,.2f}"
    )

    print(
        f"Commission: "
        f"${trade.commission_cents / 100:,.2f}"
    )

    print(
        f"Net PnL: "
        f"${trade.net_pnl_cents / 100:,.2f}"
    )

    print(
        f"Gross return: "
        f"{float(trade.gross_return_r):.3f}R"
    )

    print(
        f"Net return: "
        f"{float(trade.net_return_r):.3f}R"
    )


def main():

    print("OPENQUANT EXECUTION FOUNDATIONS")
    print("=" * 72)
    print("Constructed fills, not historical replay")

    for direction in (
        TradeDirection.LONG,
        TradeDirection.SHORT
    ):

        for reason in (
            FillReason.TAKE_PROFIT,
            FillReason.STOP_LOSS
        ):

            trade = build_trade(
                direction,
                reason,
                quantity=6
            )

            print_trade(trade)


if __name__ == "__main__":

    main()