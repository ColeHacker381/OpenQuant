import argparse

from collections import Counter, defaultdict
from dataclasses import replace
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

from openquant.strategy import iter_market_snapshots

from openquant.strategy.fpt import (
    FPT_LEGACY,
    FPT_UPDATED,
    DisplacementConfirmation,
    analyze_context,
    measure_displacement,
    qualifies_displacement,
    detect_opening_candidate,
    opening_bracket_ticks,
    StructureMode,
    StructureConfirmation,
    measure_structure,
    structure_directions
)


def audit_window(
    history,
    configurations,
    counts
):

    name = history.window.name

    for preset in configurations:

        counters = counts[preset, name]

        counters["windows"] += 1

        if history.opening_bar is None:

            counters["missing_fair_price"] += 1

    for snapshot in iter_market_snapshots(history):

        if snapshot.as_of >= history.window.end:

            break

        # Calculate the market features once.
        # Reuse them across all configurations.

        features = measure_displacement(snapshot)
        structure_cache = {}

        for preset, config in configurations.items():

            counters = counts[preset, name]

            counters["decisions"] += 1

            context = analyze_context(
                snapshot,
                config
            )

            if context.has_directional_bias:

                counters["directional_context"] += 1

            opening = detect_opening_candidate(
                snapshot,
                config
            )

            if opening is not None:

                counters["opening_candidates"] += 1

                stop, target = opening_bracket_ticks(
                    opening,
                    config
                )

                if stop > config.stop_distance_ticks:

                    counters["scaled_openings"] += 1

            structural_config = config.structure

            if structural_config not in structure_cache:

                structure_cache[structural_config] = (
                    measure_structure(
                        snapshot,
                        structural_config
                    )
                )

            structure = structure_cache[
                structural_config
            ]

            directions = structure_directions(
                structure,
                structural_config
            )

            if (
                structure.bullish is not None

                or structure.bearish is not None
            ):

                counters["structure_available"] += 1

            if directions:

                counters["structure_breaks"] += 1

            if len(directions) > 1:

                counters["dual_structure_breaks"] += 1

            structure_aligned = (
                len(directions) == 1

                and directions[0] is context.bias
            )

            displacement_aligned = (
                features is not None

                and context.has_directional_bias

                and features.direction is context.bias

                and qualifies_displacement(
                    features,
                    config.displacement
                )
            )

            if structure_aligned:

                counters["structure_aligned"] += 1

            if structure_aligned and displacement_aligned:

                counters["aligned_both"] += 1

            if structure_aligned or displacement_aligned:

                counters["aligned_either"] += 1

            if structure_aligned and not displacement_aligned:

                counters["structure_only"] += 1

            if displacement_aligned and not structure_aligned:

                counters["displacement_only"] += 1

            if features is None:

                continue

            counters["comparisons"] += 1

            if not features.contiguous:

                counters["noncontiguous"] += 1

            if not qualifies_displacement(
                features,
                config.displacement
            ):

                continue

            counters["displacements"] += 1

            counters[
                f"displacement_{context.regime.value}"
            ] += 1

            if features.breaks_previous_body:

                counters["body_confirmed"] += 1

            if features.breaks_previous_wick:

                counters["wick_confirmed"] += 1

            if (
                context.has_directional_bias

                and features.direction is context.bias
            ):

                counters["bias_aligned"] += 1

                counters[
                    f"aligned_{context.regime.value}"
                ] += 1


def print_report(
    configurations,
    specs,
    counts
):

    fields = (
        ("windows", "Windows visited"),

        ("missing_fair_price", "Missing fair price"),

        ("decisions", "Observed decisions"),

        ("comparisons", "Displacement comparisons"),

        ("noncontiguous", "Noncontiguous comparisons"),

        ("directional_context", "Directional context"),

        ("displacements", "Qualified displacements"),

        ("body_confirmed", "Also body-confirmed"),

        ("wick_confirmed", "Also wick-confirmed"),

        ("bias_aligned", "Bias-aligned displacements"),

        ("aligned_continuation", "Aligned continuation"),

        ("aligned_reversion", "Aligned reversion"),

        ("opening_candidates", "Opening candidates"),

        ("scaled_openings", "Scaled opening brackets"),

        ("structure_available", "Structure available"),

        ("structure_breaks", "Structural break candles"),

        ("dual_structure_breaks", "Dual-direction breaks"),

        ("structure_aligned", "Bias-aligned structure"),

        ("displacement_only", "Aligned displacement only"),

        ("structure_only", "Aligned structure only"),

        ("aligned_both", "Aligned displacement AND BOS"),

        ("aligned_either", "Aligned displacement OR BOS")
    )

    for preset in configurations:

        print("\n" + "=" * 80)

        print(preset.upper())

        print("=" * 80)

        for spec in specs:

            counter = counts[preset, spec.name]

            assert counter["aligned_either"] == (
                counter["bias_aligned"]

                + counter["structure_aligned"]

                - counter["aligned_both"]
            )

            assert counter["aligned_either"] == (
                counter["displacement_only"]

                + counter["structure_only"]

                + counter["aligned_both"]
            )

            print(f"\n{spec.name.upper()}")

            print("-" * 60)

            for key, label in fields:

                print(
                    f"{label:<36}"
                    f"{counter[key]:>10,}"
                )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--structure-mode",

        choices=[
            item.value

            for item in StructureMode
        ]
    )

    parser.add_argument(
        "--structure-confirmation",

        choices=[
            item.value

            for item in StructureConfirmation
        ]
    )

    parser.add_argument(
        "--structure-lookback",
        type=int
    )

    parser.add_argument(
        "--swing-left",
        type=int
    )

    parser.add_argument(
        "--swing-right",
        type=int
    )

    parser.add_argument(
        "--swing-search",
        type=int
    )

    parser.add_argument(
        "--minimum-break-ticks",
        type=int
    )

    parser.add_argument(
        "--allow-repeated-breaks",
        action="store_true"
    )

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
        default="control"
    )

    parser.add_argument(
        "--preset",
        choices=("legacy", "updated", "both"),
        default="both"
    )

    parser.add_argument(
        "--ratio-bps",
        type=int
    )

    parser.add_argument(
        "--minimum-body-ticks",
        type=int
    )

    parser.add_argument(
        "--continuation",
        type=int
    )

    parser.add_argument(
        "--confirmation",
        choices=[
            item.value

            for item in DisplacementConfirmation
        ]
    )

    parser.add_argument(
        "--allow-missing-minutes",
        action="store_true"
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

    overrides = {}

    if args.ratio_bps is not None:

        overrides["body_ratio_threshold_bps"] = (
            args.ratio_bps
        )

    if args.minimum_body_ticks is not None:

        overrides["minimum_body_ticks"] = (
            args.minimum_body_ticks
        )

    if args.confirmation is not None:

        overrides["confirmation"] = (
            DisplacementConfirmation(
                args.confirmation
            )
        )

    if args.allow_missing_minutes:

        overrides["require_contiguous"] = False

    structure_overrides = {}

    if args.structure_mode is not None:

        structure_overrides["mode"] = (
            StructureMode(args.structure_mode)
        )

    if args.structure_confirmation is not None:

        structure_overrides["confirmation"] = (
            StructureConfirmation(
                args.structure_confirmation
            )
        )

    for argument, field_name in (
        ("structure_lookback", "lookback_bars"),

        ("swing_left", "swing_left_bars"),

        ("swing_right", "swing_right_bars"),

        ("swing_search", "swing_search_bars"),

        ("minimum_break_ticks", "minimum_break_ticks")
    ):

        value = getattr(args, argument)

        if value is not None:

            structure_overrides[field_name] = value

    if args.allow_repeated_breaks:

        structure_overrides["first_break_only"] = False

    if args.allow_missing_minutes:

        structure_overrides["require_contiguous"] = False

    try:

        configurations = {
            name: replace(
                config,

                continuation_minutes=(
                    config.continuation_minutes

                    if args.continuation is None

                    else args.continuation
                ),

                displacement=replace(
                    config.displacement,
                    **overrides
                ),

                structure=replace(
                    config.structure,

                    **structure_overrides
                )
            )

            for name, config in configurations.items()
        }

    except (TypeError, ValueError) as exc:

        parser.error(str(exc))

    specs = (
        CONTROL_SCHEDULE

        if args.schedule == "control"

        else FOUR_WINDOW_SCHEDULE
    )

    started = perf_counter()

    counts = defaultdict(Counter)

    print("OPENQUANT FPT FEATURE AUDIT")

    print("=" * 80)

    print("Development partition only")
    print("No trades or profitability optimization")
    print(f"Schedule: {args.schedule}")

    for name, config in configurations.items():

        print(f"\n{name}: {config}")

    with HistoricalDataset.open(
        threads=args.threads,
        cache_size=4
    ) as dataset:

        dates = (
            dataset.partitions().development
        )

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

                audit_window(
                    history,

                    configurations,

                    counts
                )

            if index % 25 == 0 or index == len(dates):

                print(
                    f"Processed {index}/{len(dates)} dates",

                    flush=True
                )

    print_report(
        configurations,
        specs,
        counts
    )

    print(
        f"\nRuntime: "
        f"{perf_counter() - started:.3f}s"
    )

    print("FPT FEATURE AUDIT: COMPLETED")


if __name__ == "__main__":

    main()