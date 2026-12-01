from datetime import date, timedelta

from time import perf_counter

from openquant.market import (
    HistoricalDataset,
    BarInterval
)

from openquant.propfirm.ruleset import DrawdownType

from openquant.execution import (
    TradeDirection,
    TradeRequest,
    ExtremaOrder,
    IncrementalExecution,
    build_trade_equity_trace,
    apply_trade_equity_trace
)

from scripts.demo_account_replay import build_lifecycle

from scripts.demo_sizing import build_config


def money(cents):

    return f"${cents / 100:,.2f}"


def run_incremental(
    lifecycle,
    request,
    config,
    candles,
    deadline,
    order
):

    execution = IncrementalExecution(
        lifecycle,

        request,

        config,

        exit_deadline=deadline,

        extrema_order=order
    )

    for bar in candles:

        if bar.end_timestamp <= request.submitted_at:

            continue

        execution.on_bar(bar)

        if execution.done:

            break

    if not execution.done:

        execution.advance_to(deadline)

    return execution


def main():

    started = perf_counter()

    config = build_config()

    with HistoricalDataset.open(
        threads=8
    ) as dataset:

        session = dataset.get_session(
            date(2025, 3, 19)
        )

        candles = session.history(
            BarInterval.SECOND_1
        ).bars

        request = TradeRequest(
            submitted_at=(
                session.research_start
                + timedelta(hours=1)
            ),

            market_symbol=session.symbol,

            direction=TradeDirection.SHORT,

            quantity=6,

            stop_distance_ticks=100,

            target_distance_ticks=300
        )

        print("OPENQUANT INCREMENTAL EXECUTION")

        print("=" * 80)

        print("Fictional prop firm rules")

        print(f"Contract: {session.symbol}")

        print("Six MNQ, NQ price proxy")

        print("Stop: 25 points")

        print("Target: 75 points")

        comparisons = 0

        differences = 0

        for order in ExtremaOrder:

            for drawdown_type in (
                DrawdownType.STATIC,

                DrawdownType.TRAILING_EOD,

                DrawdownType.TRAILING_INTRADAY
            ):

                for distance in (500, 750, 1000):

                    lifecycle = build_lifecycle(
                        session.research_start,

                        drawdown_type=drawdown_type,

                        drawdown_amount=distance
                    )

                    execution = run_incremental(
                        lifecycle,

                        request,

                        config,

                        candles,

                        session.research_end,

                        order
                    )

                    account = lifecycle.account

                    trade = execution.trade

                    assert trade is not None

                    assert account.trade_count == 1

                    assert account.unrealized_pnl_cents == 0

                    assert not (
                        account.terminal_liquidation_pending
                    )

                    assert (
                        account.realized_pnl_cents
                        == trade.net_pnl_cents
                    )

                    # Run the independent retrospective
                    # reference only after incremental
                    # execution has finished.

                    reference_lifecycle = build_lifecycle(
                        session.research_start,

                        drawdown_type=drawdown_type,

                        drawdown_amount=distance
                    )

                    trace = build_trade_equity_trace(
                        request,

                        config,

                        candles,

                        exit_deadline=session.research_end,

                        extrema_order=order
                    )

                    reference = apply_trade_equity_trace(
                        reference_lifecycle,

                        trace
                    )

                    reference_trade = (
                        reference.settled_trade
                    )

                    matches = (
                        trade.exit_reason
                        == reference_trade.exit_reason

                        and trade.exit.price_ticks
                        == reference_trade.exit.price_ticks

                        and trade.exit.bar_timestamp
                        == reference_trade.exit.bar_timestamp

                        and trade.net_pnl_cents
                        == reference_trade.net_pnl_cents

                        and account.status
                        == reference_lifecycle.account.status
                    )

                    comparisons += 1

                    differences += int(not matches)

                    print("\n" + "-" * 80)

                    print(
                        f"{drawdown_type.value.upper()} "
                        f"| ${distance} "
                        f"| {order.value}"
                    )

                    print(
                        f"Incremental status: "
                        f"{execution.status.value}"
                    )

                    print(
                        f"Account status: "
                        f"{account.status.value}"
                    )

                    print(
                        f"Exit reason: "
                        f"{trade.exit_reason.value}"
                    )

                    print(
                        f"Exit price: "
                        f"{trade.exit.price_ticks / 4:,.2f}"
                    )

                    print(
                        f"Exit available: "
                        f"{trade.exit.available_at}"
                    )

                    print(
                        f"Observed bars: "
                        f"{execution.observed_bars:,}"
                    )

                    print(
                        f"Equity marks: "
                        f"{execution.marks_processed:,}"
                    )

                    print(
                        f"Unobserved seconds: "
                        f"{execution.missing_seconds_while_open}"
                    )

                    print(
                        f"Realized PnL: "
                        f"{money(trade.net_pnl_cents)}"
                    )

                    print(
                        f"Final balance: "
                        f"{money(account.balance_cents)}"
                    )

                    print(
                        f"Reference PnL: "
                        f"{money(reference_trade.net_pnl_cents)}"
                    )

                    print(
                        "Reference agreement: "
                        + (
                            "MATCH"
                            if matches
                            else "DIFFERENT — REVIEW"
                        )
                    )

        print("\n" + "=" * 80)

        print(
            f"Reference comparisons: {comparisons}"
        )

        print(
            f"Matching executions: "
            f"{comparisons - differences}"
        )

        print(
            f"Differences requiring review: "
            f"{differences}"
        )

    print(
        f"\nTotal runtime: "
        f"{perf_counter() - started:.3f}s"
    )


if __name__ == "__main__":

    main()