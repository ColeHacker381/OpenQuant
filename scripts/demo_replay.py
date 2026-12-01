import argparse

from datetime import date, timedelta
from dataclasses import replace
from time import perf_counter
from zoneinfo import ZoneInfo

from openquant.market import (
    HistoricalDataset,
    BarInterval,
    NQ
)

from openquant.execution import (
    TradeRequest,
    TradeDirection,
    RiskMode,
    IntrabarPolicy,
    ReplaySettings,
    size_position,
    replay_trade
)

from scripts.demo_sizing import build_config


NEW_YORK = ZoneInfo("America/New_York")


def print_result(result):

    print(f"Status: {result.status.value}")

    print(f"Ambiguous: {result.ambiguous}")

    print(f"Gap stop: {result.gap_stop}")

    print(
        f"Entry wait: "
        f"{result.entry_wait_seconds}s"
    )

    print(
        f"Observed execution bars: "
        f"{result.observed_bars:,}"
    )

    print(
        f"Unobserved seconds while open: "
        f"{result.missing_seconds_while_open}"
    )

    position = result.position

    if position is not None:

        print(
            "Entry bar: "
            f"{position.entry.bar_timestamp.astimezone(NEW_YORK)}"
        )

        print(
            f"Entry price: "
            f"{position.entry_price_ticks / 4:,.2f}"
        )

        print(
            f"Stop price: "
            f"{position.stop_price_ticks / 4:,.2f}"
        )

        print(
            f"Target price: "
            f"{position.target_price_ticks / 4:,.2f}"
        )

        print(
            f"MAE: "
            f"{result.maximum_adverse_excursion_ticks / 4:.2f} pts"
            f" | ${result.mae_cents / 100:,.2f}"
        )

        print(
            f"MFE: "
            f"{result.maximum_favorable_excursion_ticks / 4:.2f} pts"
            f" | ${result.mfe_cents / 100:,.2f}"
        )

    trade = result.trade

    if trade is None:

        print("Realized trade PnL: unresolved or no entry")

        return

    print(
        f"Exit reason: "
        f"{trade.exit_reason.value}"
    )

    print(
        "Exit bar: "
        f"{trade.exit.bar_timestamp.astimezone(NEW_YORK)}"
    )

    print(
        f"Exit price: "
        f"{trade.exit.price_ticks / 4:,.2f}"
    )

    print(
        f"Holding duration (bar timestamps): "
        f"{trade.elapsed_bar_seconds}s"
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
        f"Net return: "
        f"{float(trade.net_return_r):.4f}R"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=date(2025, 3, 19)
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    args = parser.parse_args()

    started = perf_counter()

    config = build_config()

    with HistoricalDataset.open(
        threads=args.threads
    ) as dataset:

        if args.date not in dataset.partitions().development:

            parser.error(
                "Select a development-partition date"
            )

        session = dataset.get_session(
            args.date
        )

        candles = session.history(
            BarInterval.SECOND_1
        )

        print("OPENQUANT HISTORICAL EXECUTION REPLAY")

        print("=" * 72)

        print(f"Date: {session.trading_date}")

        print(f"Market contract: {session.symbol}")

        print(f"Execution instrument: MNQ")

        print(f"NQ price proxy: {config.uses_price_proxy}")

        print(f"Available candles: {len(candles):,}")

        print("Independent demonstration scenarios")

        for offset in (1, 30, 60):

            for direction in TradeDirection:

                for stop, target in (
                    (25, 38),
                    (25, 25),
                    (25, 75)
                ):

                    stop_ticks = NQ.price_to_ticks(stop)

                    target_ticks = NQ.price_to_ticks(target)

                    sizing = size_position(
                        config,

                        stop_distance_ticks=stop_ticks,

                        risk_budget_cents=30_000,

                        risk_mode=RiskMode.GROSS,

                        max_contracts=20
                    )

                    if not sizing.can_trade:
                        continue

                    request = TradeRequest(
                        submitted_at=(
                            session.research_start
                            + timedelta(minutes=offset)
                        ),

                        market_symbol=session.symbol,

                        direction=direction,

                        quantity=sizing.quantity,

                        stop_distance_ticks=stop_ticks,

                        target_distance_ticks=target_ticks
                    )

                    result = replay_trade(
                        request=request,

                        config=replace(
                            config,

                            intrabar_policy=(
                                IntrabarPolicy.STOP_FIRST
                            )
                        ),

                        candles=candles,

                        exit_deadline=session.research_end,

                        settings=ReplaySettings(
                            target_penetration_ticks=1,

                            maximum_entry_delay_seconds=10
                        )
                    )

                    print("\n" + "-" * 72)

                    print(
                        f"{direction.value.upper()} "
                        f"| Entry request: "
                        f"{request.submitted_at.astimezone(NEW_YORK):%H:%M:%S}"
                        f" | SL: {stop} "
                        f"| TP: {target}"
                    )

                    print_result(result)

    print(
        f"\nTotal runtime: "
        f"{perf_counter() - started:.3f}s"
    )


if __name__ == "__main__":

    main()