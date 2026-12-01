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
    MarketRegime,
    BRACKET_FIXED,
    BRACKET_ADAPTIVE,
    iter_setups,
    plan_bracket,
    resolve_bracket
)


CAPTURE_FRACTIONS = (
    2500, 5000, 7500, 10000
)


def audit_setup(
    setup,
    config,
    policies,
    counts,
    ratios,
    targets
):

    for name, policy in policies.items():

        key = (
            setup.window,
            name,
            setup.regime.value
        )

        counter = counts[key]

        counter["attempted"] += 1

        result = plan_bracket(
            setup, config, policy
        )

        if not result.accepted:

            counter["rejected"] += 1

            counter[result.rejection.value] += 1

            continue

        plan = result.plan

        # Resolving at the original signal price
        # must preserve the original geometry.
        resolved = resolve_bracket(
            plan,
            setup.signal_price_ticks
        )

        assert resolved.accepted

        assert (
            resolved.geometry
            == plan.signal_geometry
        )

        counter["accepted"] += 1

        ratios[key].append(plan.reward_risk)

        targets[key].append(
            plan.target_distance_ticks
        )

        for threshold in (1, 2, 3, 4):

            if plan.reward_risk >= threshold:

                counter[f"at_least_{threshold}r"] += 1

        if plan.reward_risk >= 1.5:

            counter["at_least_1_5r"] += 1

        if setup.regime is MarketRegime.REVERSION:

            if (
                plan.target_distance_ticks
                > setup.reversion_distance_ticks
            ):

                counter["beyond_fair"] += 1

                if name != "fixed":

                    raise RuntimeError(
                        "Adaptive target exceeds fair value"
                    )


def print_report(specs, policies, counts, ratios, targets):

    for spec in specs:

        print("\n" + "=" * 100)

        print(spec.name.upper())

        print("=" * 100)

        # All current policies have the same
        # continuation rule. Report it once.
        continuation = counts[
            spec.name,
            "fixed",
            "continuation"
        ]

        print(
            f"Continuation plans: "
            f"{continuation['accepted']:,}"
        )

        print("\nREVERSION PLANS")

        print(
            f"{'Policy':<15}"
            f"{'Attempts':>10}"
            f"{'Accepted':>10}"
            f"{'Rejected':>10}"
            f"{'Med TP':>10}"
            f"{'Med RRR':>10}"
            f"{'>=1R':>9}"
            f"{'>=1.5R':>9}"
            f"{'>=2R':>9}"
            f"{'Beyond F':>10}"
        )

        for name in policies:

            key = (
                spec.name,
                name,
                "reversion"
            )

            counter = counts[key]

            attempted = counter["attempted"]

            accepted = counter["accepted"]

            rejected = counter["rejected"]

            assert attempted == accepted + rejected

            assert len(ratios[key]) == accepted

            assert len(targets[key]) == accepted

            median_ratio = (
                float(median(ratios[key]))

                if accepted
                else 0
            )

            median_target = (
                median(targets[key]) / 4

                if accepted
                else 0
            )

            print(
                f"{name:<15}"
                f"{attempted:>10,}"
                f"{accepted:>10,}"
                f"{rejected:>10,}"
                f"{median_target:>10.2f}"
                f"{median_ratio:>10.3f}"
                f"{counter['at_least_1r']:>9,}"
                f"{counter['at_least_1_5r']:>9,}"
                f"{counter['at_least_2r']:>9,}"
                f"{counter['beyond_fair']:>10,}"
            )

            if rejected:

                print(
                    "  Rejections: "

                    f"small target="
                    f"{counter['target_too_small']:,}, "

                    f"low RRR="
                    f"{counter['reward_risk_too_low']:,}, "

                    f"no reversion distance="
                    f"{counter['no_reversion_distance']:,}"
                )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int)

    parser.add_argument(
        "--threads", type=int, default=8
    )

    parser.add_argument(
        "--preset",
        choices=("legacy", "updated"),
        default="updated"
    )

    parser.add_argument(
        "--schedule",
        choices=("control", "four"),
        default="four"
    )

    parser.add_argument(
        "--stop-ticks",
        type=int,
        default=100
    )

    parser.add_argument(
        "--min-rrr-bps",
        type=int,
        default=0
    )

    parser.add_argument(
        "--min-target-ticks",
        type=int,
        default=1
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")

    if args.threads < 1:
        parser.error("Threads must be positive")

    preset = (
        FPT_UPDATED
        if args.preset == "updated"
        else FPT_LEGACY
    )

    try:

        config = replace(
            preset,
            stop_distance_ticks=args.stop_ticks
        )

        policies = {
            "fixed": BRACKET_FIXED
        }

        for capture in CAPTURE_FRACTIONS:

            policies[f"fair_{capture // 100}"] = replace(
                BRACKET_ADAPTIVE,

                fair_capture_bps=capture,

                minimum_reward_risk_bps=(
                    args.min_rrr_bps
                ),

                minimum_target_ticks=(
                    args.min_target_ticks
                )
            )

    except (TypeError, ValueError) as exc:

        parser.error(str(exc))

    specs = (
        FOUR_WINDOW_SCHEDULE
        if args.schedule == "four"
        else CONTROL_SCHEDULE
    )

    counts = defaultdict(Counter)
    ratios = defaultdict(list)
    targets = defaultdict(list)

    started = perf_counter()

    print("OPENQUANT FPT BRACKET AUDIT")
    print("=" * 100)

    print("Development partition only")

    print("Signal-price geometry — no executions")

    print(f"Strategy: {args.preset}")

    print(f"Stop distance: {args.stop_ticks / 4:.2f} pts")

    print(f"Strategy configuration: {config}")

    print(f"Bracket policies: {policies}")

    with HistoricalDataset.open(
        threads=args.threads,
        cache_size=4
    ) as dataset:

        dates = dataset.partitions().development

        if args.limit is not None:
            dates = dates[:args.limit]

        print(f"Dates: {len(dates)}")

        print(f"Dataset: {dataset.dataset_fingerprint}")

        print(f"Index: {dataset.index_fingerprint}")

        for index, trading_date in enumerate(
            dates, start=1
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
                trading_date, specs
            ):

                if not window_within_schedule(
                    window, segments
                ):
                    continue

                history = extract_window_history(
                    window,
                    session.symbol,
                    full.bars
                )

                # Detect each setup once.
                # Compare every bracket policy on it.
                for setup in iter_setups(
                    history, config
                ):

                    audit_setup(
                        setup,

                        config,

                        policies,

                        counts,

                        ratios,

                        targets
                    )

            if index % 25 == 0 or index == len(dates):

                print(
                    f"Processed {index}/{len(dates)} dates",
                    flush=True
                )

    print_report(
        specs,
        policies,
        counts,
        ratios,
        targets
    )

    print(
        f"\nRuntime: "
        f"{perf_counter() - started:.3f}s"
    )

    print("FPT BRACKET AUDIT: COMPLETED")


if __name__ == "__main__":
    main()