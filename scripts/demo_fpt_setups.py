import argparse

from collections import Counter, defaultdict
from dataclasses import replace
from statistics import median
from time import perf_counter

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

from openquant.strategy.fpt import (
    FPT_LEGACY,
    FPT_UPDATED,
    EntryMode,
    StructureMode,
    MarketRegime,
    iter_setups
)


def audit_window(
    history,
    config,
    counts,
    distances,
    remaining
):

    counts["windows"] += 1

    for setup in iter_setups(
        history,
        config
    ):

        counts["setups"] += 1

        counts[setup.kind.value] += 1

        counts[setup.regime.value] += 1

        counts[setup.direction.value] += 1

        if setup.seconds_remaining <= 60:

            counts["final_minute"] += 1

        if setup.regime is MarketRegime.REVERSION:

            distance = setup.reversion_distance_ticks

            assert distance > 0

            distances.append(distance)

            remaining.append(
                setup.seconds_remaining
            )

            for points in (25, 38, 75, 100, 150, 200):

                if distance >= points * 4:

                    counts[f"distance_{points}"] += 1


def print_report(
    configurations,
    specs,
    counts,
    distances,
    remaining
):

    for preset in configurations:

        print("\n" + "=" * 80)

        print(preset.upper())

        print("=" * 80)

        totals = Counter()

        for spec in specs:

            key = (preset, spec.name)

            counter = counts[key]

            totals.update(counter)

            values = distances[key]

            times = remaining[key]

            assert counter["setups"] == sum(
                counter[k]

                for k in (
                    "opening",
                    "displacement",
                    "structure",
                    "both"
                )
            )

            assert counter["setups"] == (
                counter["continuation"]
                + counter["reversion"]
            )

            assert counter["setups"] == (
                counter["long"]
                + counter["short"]
            )

            assert len(values) == counter["reversion"]

            print(f"\n{spec.name.upper()}")

            print("-" * 60)

            for label in (
                "windows",
                "setups",
                "opening",
                "displacement",
                "structure",
                "both",
                "continuation",
                "reversion",
                "long",
                "short",
                "final_minute"
            ):

                print(
                    f"{label.replace('_', ' ').title():<36}"
                    f"{counter[label]:>10,}"
                )

            windows = counter["windows"]

            if windows:

                print(
                    f"{'Setups per window':<36}"
                    f"{counter['setups'] / windows:>10.2f}"
                )

            if not values:

                continue

            print("\nREVERSION GEOMETRY")

            print(
                f"{'Median fair distance (points)':<36}"
                f"{median(values) / 4:>10.2f}"
            )

            print(
                f"{'Median remaining minutes':<36}"
                f"{median(times) / 60:>10.2f}"
            )

            for points in (25, 38, 75, 100, 150, 200):

                number = counter[
                    f"distance_{points}"
                ]

                percentage = (
                    100 * number / len(values)
                )

                print(
                    f"At least {points:>3} points:"
                    f"{number:>10,}"
                    f" ({percentage:>6.2f}%)"
                )

        print("\nCOMBINED TOTALS")

        print("-" * 60)

        for label in (
            "windows",
            "setups",
            "continuation",
            "reversion",
            "opening",
            "displacement",
            "structure",
            "both"
        ):

            print(
                f"{label.title():<36}"
                f"{totals[label]:>10,}"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    parser.add_argument(
        "--schedule",
        choices=("control", "four"),
        default="four"
    )

    parser.add_argument(
        "--preset",
        choices=("legacy", "updated", "both"),
        default="both"
    )

    parser.add_argument(
        "--entry-mode",

        choices=[
            mode.value
            for mode in EntryMode
        ]
    )

    parser.add_argument(
        "--structure-mode",

        choices=[
            mode.value
            for mode in StructureMode
        ]
    )

    parser.add_argument(
        "--continuation-technical",

        choices=("preset", "allow", "deny"),

        default="preset"
    )

    parser.add_argument(
        "--minimum-fair-distance-ticks",
        type=int
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error("Limit must be positive")

    if args.threads < 1:

        parser.error("Threads must be positive")

    configurations = {
        "legacy": FPT_LEGACY,

        "updated": FPT_UPDATED
    }

    if args.preset != "both":

        configurations = {
            args.preset: configurations[args.preset]
        }

    for name, config in configurations.items():

        entry = config.entry

        structure = config.structure

        if args.entry_mode is not None:

            entry = replace(
                entry,

                mode=EntryMode(
                    args.entry_mode
                )
            )

        if args.structure_mode is not None:

            structure = replace(
                structure,

                mode=StructureMode(
                    args.structure_mode
                )
            )

        if args.continuation_technical != "preset":

            entry = replace(
                entry,

                allow_continuation_technical=(
                    args.continuation_technical
                    == "allow"
                )
            )

        minimum = (
            config.minimum_fair_distance_ticks

            if args.minimum_fair_distance_ticks is None

            else args.minimum_fair_distance_ticks
        )

        try:

            configurations[name] = replace(
                config,

                entry=entry,

                structure=structure,

                minimum_fair_distance_ticks=minimum
            )

        except (TypeError, ValueError) as exc:

            parser.error(str(exc))

    specs = (
        FOUR_WINDOW_SCHEDULE

        if args.schedule == "four"

        else CONTROL_SCHEDULE
    )

    counts = defaultdict(Counter)

    distances = defaultdict(list)

    remaining = defaultdict(list)

    started = perf_counter()

    print("OPENQUANT FPT SETUP AUDIT")

    print("=" * 80)

    print("Development partition only")
    print("Account-independent market setups")
    print("No orders, fills or profitability estimates")

    for name, config in configurations.items():

        print(f"\n{name}: {config}")

    with HistoricalDataset.open(
        threads=args.threads,
        cache_size=4
    ) as dataset:

        dates = dataset.partitions().development

        if args.limit is not None:

            dates = dates[:args.limit]

        print(f"\nDates: {len(dates)}")

        print(f"Dataset: {dataset.dataset_fingerprint}")

        print(f"Index: {dataset.index_fingerprint}")

        for index, trading_date in enumerate(
            dates,
            start=1
        ):

            session = dataset.get_session(
                trading_date
            )

            full = session.history(
                BarInterval.SECOND_1,

                window=SessionWindow.FULL_SESSION
            )

            segments = session.window_segments(
                SessionWindow.FULL_SESSION
            )

            for window in resolve_schedule(
                trading_date,
                specs
            ):

                if not window_within_schedule(
                    window,
                    segments
                ):

                    continue

                history = extract_window_history(
                    window,

                    session.symbol,

                    full.bars
                )

                for name, config in configurations.items():

                    key = (name, window.name)

                    audit_window(
                        history,

                        config,

                        counts[key],

                        distances[key],

                        remaining[key]
                    )

            if index % 25 == 0 or index == len(dates):

                print(
                    f"Processed {index}/{len(dates)} dates",

                    flush=True
                )

    print_report(
        configurations,

        specs,

        counts,

        distances,

        remaining
    )

    print(
        f"\nRuntime: "
        f"{perf_counter() - started:.3f}s"
    )

    print("FPT SETUP AUDIT: COMPLETED")


if __name__ == "__main__":

    main()