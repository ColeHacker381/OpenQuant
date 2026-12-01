import argparse

from collections import Counter
from datetime import date
from zoneinfo import ZoneInfo

from openquant.market import (
    HistoricalDataset,
    BarInterval,
    SessionWindow
)

from openquant.market.windows import (
    FOUR_WINDOW_SCHEDULE,
    CONTROL_SCHEDULE,
    resolve_schedule,
    window_within_schedule,
    extract_window_history
)

from openquant.strategy import (
    iter_market_snapshots
)

from openquant.strategy.fpt import (
    FPTConfig,
    analyze_context
)


NEW_YORK = ZoneInfo("America/New_York")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=date(2025, 3, 19)
    )

    parser.add_argument(
        "--schedule",
        choices=("control", "four"),
        default="control"
    )

    parser.add_argument(
        "--continuation",
        type=int,
        default=15
    )

    parser.add_argument(
        "--minimum-distance-ticks",
        type=int,
        default=1
    )

    args = parser.parse_args()

    config = FPTConfig(
        continuation_minutes=args.continuation,

        minimum_fair_distance_ticks=(
            args.minimum_distance_ticks
        )
    )

    specs = (
        CONTROL_SCHEDULE

        if args.schedule == "control"

        else FOUR_WINDOW_SCHEDULE
    )

    print("OPENQUANT FPT MARKET CONTEXT")
    print("=" * 80)

    print("Provisional FPT interpretation")
    print("Context analysis only — no trades")

    print(
        f"Continuation period: "
        f"{config.continuation_minutes} minutes"
    )

    with HistoricalDataset.open(
        threads=8
    ) as dataset:

        if args.date not in dataset.partitions().development:

            parser.error(
                "Date must belong to the "
                "development partition"
            )

        session = dataset.get_session(args.date)

        full = session.history(
            BarInterval.SECOND_1,

            window=SessionWindow.FULL_SESSION
        )

        segments = session.window_segments(
            SessionWindow.FULL_SESSION
        )

        print(f"Date: {session.trading_date}")

        print(f"Contract: {session.symbol}")

        print(f"Dataset: {dataset.dataset_fingerprint}")

        print(f"Index: {dataset.index_fingerprint}")

        for window in resolve_schedule(
            args.date,
            specs
        ):

            if not window_within_schedule(
                window,
                segments
            ):

                print(f"\nSkipping {window.name}")

                continue

            history = extract_window_history(
                window,

                session.symbol,

                full.bars
            )

            print("\n" + "=" * 80)

            print(window.name.upper())

            print("=" * 80)

            print(
                f"{'Time ET':<12}"
                f"{'Price':>12}"
                f"{'Fair':>12}"
                f"{'Distance':>12}"
                f"{'Regime':>16}"
                f"{'Bias':>10}"
            )

            counts = Counter()

            previous = None

            for snapshot in iter_market_snapshots(
                history
            ):

                if snapshot.as_of >= window.end:

                    break

                context = analyze_context(
                    snapshot,
                    config
                )

                counts[
                    (
                        context.regime.value,

                        context.bias.value
                    )
                ] += 1

                state = (
                    context.regime,

                    context.bias
                )

                elapsed = (
                    context.elapsed_seconds // 60
                )

                # Display initial context, state
                # transitions and periodic checkpoints.

                if (
                    previous != state

                    or elapsed % 15 == 0
                ):

                    local = snapshot.as_of.astimezone(
                        NEW_YORK
                    )

                    fair = (
                        "N/A"

                        if context.fair_price_ticks is None

                        else (
                            f"{context.fair_price_ticks / 4:,.2f}"
                        )
                    )

                    distance = (
                        "N/A"

                        if context.displacement_ticks is None

                        else (
                            f"{context.displacement_ticks / 4:+.2f}"
                        )
                    )

                    print(
                        f"{local:%H:%M:%S}    "
                        f"{context.current_price_ticks / 4:>12,.2f}"
                        f"{fair:>12}"
                        f"{distance:>12}"
                        f"{context.regime.value:>16}"
                        f"{context.bias.value:>10}"
                    )

                previous = state

            print("\nCONTEXT DISTRIBUTION")

            for (regime, bias), count in sorted(
                counts.items()
            ):

                print(
                    f"{regime:<16}"
                    f"{bias:<12}"
                    f"{count:>8}"
                )

    print("\nFPT CONTEXT ANALYSIS: COMPLETED")


if __name__ == "__main__":

    main()