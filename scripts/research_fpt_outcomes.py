import argparse

from scripts.fpt_parameters import (
    add_market_arguments,
    apply_market_overrides
)

from collections import defaultdict
from dataclasses import replace
from time import perf_counter

from pathlib import Path

from openquant.execution import ReplaySettings

from openquant.research.persistence import (
    encode_snapshot,
    capture_environment
)

from openquant.research.outcome_archive import (
    write_outcome_archive
)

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
    BRACKET_FIXED,
    BRACKET_ADAPTIVE
)

from openquant.research.fpt_outcomes import (
    OutcomePolicy,
    iter_window_outcomes,
    summarize_outcomes
)

from scripts.demo_sizing import build_config


def build_policies(min_rrr_bps=0):

    policies = [
        OutcomePolicy(
            name="fixed",
            brackets=BRACKET_FIXED
        )
    ]

    for capture in (2500, 5000, 7500, 10000):

        policies.append(
            OutcomePolicy(
                name=f"fair_{capture // 100}",
                brackets=replace(
                    BRACKET_ADAPTIVE,
                    fair_capture_bps=capture,
                    minimum_reward_risk_bps=min_rrr_bps
                )
            )
        )

    for capture in (7500, 10000):

        policies.append(
            OutcomePolicy(
                name=f"tight_fair_{capture // 100}",
                brackets=replace(
                    BRACKET_ADAPTIVE,
                    fair_capture_bps=capture,
                    minimum_reward_risk_bps=min_rrr_bps
                ),
                reversion_stop_ticks=40
            )
        )

    return tuple(policies)


def number(value, decimals=2):

    if value is None:
        return "N/A"

    return f"{float(value):.{decimals}f}"


def print_report(groups):

    for (window, regime), policies in sorted(groups.items()):

        print("\n" + "=" * 110)
        print(f"{window.upper()} | {regime.upper()}")
        print("=" * 110)

        print(
            f"{'Policy':<18}"
            f"{'Setups':>8}"
            f"{'Closed':>8}"
            f"{'Win %':>9}"
            f"{'EV $':>10}"
            f"{'Mean R':>10}"
            f"{'PF':>9}"
            f"{'Unresolved':>12}"
        )

        for name, outcomes in policies.items():

            stats = summarize_outcomes(outcomes)

            win_pct = (
                None if stats.win_rate is None
                else stats.win_rate * 100
            )

            ev_dollars = (
                None if stats.expectancy_cents is None
                else stats.expectancy_cents / 100
            )

            print(
                f"{name:<18}"
                f"{stats.attempts:>8,}"
                f"{stats.closed:>8,}"
                f"{number(win_pct):>9}"
                f"{number(ev_dollars):>10}"
                f"{number(stats.mean_net_r, 4):>10}"
                f"{number(stats.profit_factor):>9}"
                f"{stats.unresolved:>12,}"
            )

        print("\nDETAILED OUTCOMES")

        for name, outcomes in policies.items():

            stats = summarize_outcomes(outcomes)

            print(f"\n{name}")

            print(f"  Statuses: {dict(stats.statuses)}")
            print(f"  Exits: {dict(stats.exit_reasons)}")

            print(
                f"  W/L/BE: "
                f"{stats.wins}/{stats.losses}/{stats.breakeven}"
            )

            avg_win = stats.average_win_cents
            avg_loss = stats.average_loss_cents

            print(
                "  Mean win/loss: $"
                f"{number(None if avg_win is None else avg_win / 100)}"
                " / $"
                f"{number(None if avg_loss is None else avg_loss / 100)}"
            )

            print(
                f"  Median executed RRR: "
                f"{number(stats.median_executed_rrr, 3)}"
            )

            print(
                f"  Median holding seconds: "
                f"{number(stats.median_holding_seconds)}"
            )

            print(
                f"  Mean MAE/MFE ticks: "
                f"{number(stats.mean_mae_ticks)} / "
                f"{number(stats.mean_mfe_ticks)}"
            )

            print(f"  Ambiguous paths: {stats.ambiguous_paths}")
            print(f"  Gap stops: {stats.gap_stops}")

            print(
                "  Paths with missing seconds: "
                f"{stats.paths_with_missing_seconds}"
            )

            print(
                f"  Commission: "
                f"${stats.commission_cents / 100:,.2f}"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)

    parser.add_argument(
        "--reference",
        action="store_true",
        help="Disable prepared replay optimization"
    )

    parser.add_argument(
        "--verify-reference",
        action="store_true",
        help="Compare every outcome against reference replay"
    )

    parser.add_argument(
        "--archive",
        type=Path,
        help="Save all research outcomes to SQLite"
    )

    parser.add_argument(
        "--preset",
        choices=("legacy", "updated"),
        default="updated"
    )

    parser.add_argument(
        "--schedule",
        choices=(
            "control", "four",
            "asia", "london", "ny_am", "ny_pm"
        ),
        default="control"
    )

    parser.add_argument(
        "--policy",
        default=None,
        help="Evaluate only the named policy"
    )

    parser.add_argument(
        "--min-rrr-bps",
        type=int,
        default=0
    )

    parser.add_argument(
        "--flatten-lead",
        type=int,
        default=60
    )

    add_market_arguments(parser)

    parser.add_argument(
        "--stop-ticks",
        type=int,
        default=100
    )

    args = parser.parse_args()

    if args.reference and args.verify_reference:

        parser.error(
            "Reference mode and verification mode "
            "are mutually exclusive"
        )

    if (
        args.archive is not None
        and args.archive.exists()
    ):

        parser.error(
            f"Archive already exists: {args.archive}"
        )

    if args.limit < 1 or args.threads < 1:
        parser.error("Limit and threads must be positive")

    if args.flatten_lead < 0:
        parser.error("Flatten lead cannot be negative")

    config = (
        FPT_UPDATED
        if args.preset == "updated"
        else FPT_LEGACY
    )

    try:

        config = replace(
            config,

            stop_distance_ticks=args.stop_ticks
        )

        config = apply_market_overrides(
            config,
            args
        )

    except (ValueError, TypeError) as exc:

        parser.error(str(exc))

    if args.schedule == "control":

        specs = CONTROL_SCHEDULE

    elif args.schedule == "four":

        specs = FOUR_WINDOW_SCHEDULE

    else:

        specs = tuple(
            spec
            for spec in FOUR_WINDOW_SCHEDULE
            if spec.name == args.schedule
        )

    try:
        policies = build_policies(args.min_rrr_bps)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))

    if args.policy is not None:

        policies = tuple(
            policy for policy in policies
            if policy.name == args.policy
        )

        if not policies:
            parser.error("Unknown outcome policy")

    execution = build_config()

    settings = ReplaySettings()

    verified = 0

    groups = defaultdict(
        lambda: defaultdict(list)
    )

    started = perf_counter()

    print("OPENQUANT FPT OUTCOME RESEARCH")
    print("=" * 110)
    print("Development partition only")
    print("One MNQ per hypothetical trade")
    print("Overlapping counterfactual outcomes permitted")
    print("Not an account equity curve")

    print(f"Strategy: {args.preset}")
    print(f"Configuration: {config}")
    print(f"Execution: {execution}")
    print(f"Flatten lead: {args.flatten_lead}s")

    for policy in policies:
        print(policy)

    evaluated = 0

    with HistoricalDataset.open(
        threads=args.threads,
        cache_size=4
    ) as dataset:

        dates = dataset.partitions().development[:args.limit]

        print(f"\nDates: {len(dates)}")
        print(f"Dataset: {dataset.dataset_fingerprint}")
        print(f"Index: {dataset.index_fingerprint}")

        for index, trading_date in enumerate(dates, start=1):

            session = dataset.get_session(trading_date)

            full = session.history(
                BarInterval.SECOND_1,
                window=SessionWindow.FULL_SESSION
            )

            segments = session.window_segments(
                SessionWindow.FULL_SESSION
            )

            for window in resolve_schedule(trading_date, specs):

                if not window_within_schedule(window, segments):
                    continue

                history = extract_window_history(
                    window,
                    session.symbol,
                    full.bars
                )

                outcomes = iter_window_outcomes(
                    history,
                    config,
                    policies,
                    execution,
                    settings=settings,
                    flatten_lead_seconds=args.flatten_lead,
                    use_prepared=not args.reference
                )

                if args.verify_reference:

                    reference = iter_window_outcomes(
                        history,
                        config,
                        policies,
                        execution,
                        settings=settings,
                        flatten_lead_seconds=args.flatten_lead,
                        use_prepared=False
                    )

                    for actual, expected in zip(
                        outcomes,
                        reference,
                        strict=True
                    ):

                        if actual != expected:

                            raise RuntimeError(
                                "Prepared replay mismatch: "
                                f"{actual.setup.key} "
                                f"{actual.policy.name}"
                            )

                        key = (
                            window.name,
                            actual.setup.regime.value
                        )

                        groups[key][actual.policy.name].append(
                            actual
                        )

                        evaluated += 1
                        verified += 1

                else:

                    for outcome in outcomes:

                        key = (
                            window.name,
                            outcome.setup.regime.value
                        )

                        groups[key][outcome.policy.name].append(
                            outcome
                        )

                        evaluated += 1

            if index % 10 == 0 or index == len(dates):

                print(
                    f"Processed {index}/{len(dates)} dates"
                    f" | Evaluated: {evaluated:,}",
                    flush=True
                )

        if args.archive is not None:

            metadata = {
                "partition": "development",

                "preset": args.preset,

                "schedule": args.schedule,

                "trading_dates": [
                    trading_date.isoformat()
                    for trading_date in dates
                ],

                "dataset_fingerprint": (
                    dataset.dataset_fingerprint
                ),

                "index_fingerprint": (
                    dataset.index_fingerprint
                ),

                "strategy": encode_snapshot(config),

                "policies": encode_snapshot(policies),

                "execution": encode_snapshot(execution),

                "replay_settings": (
                    encode_snapshot(settings)
                ),

                "window_specs": [
                    {
                        "name": spec.name,

                        "opening_time": spec.opening_time.isoformat(),

                        "duration_minutes": spec.duration_minutes,

                        "timezone_name": spec.timezone_name,

                        "day_offset": spec.day_offset
                    }
                    for spec in specs
                ],

                "flatten_lead_seconds": args.flatten_lead,

                "prepared_replay": not args.reference,

                "reference_verified": verified,

                "quantity": 1,

                "overlapping_outcomes": True,

                "environment": encode_snapshot(
                    capture_environment()
                )
            }

            archived = (
                outcome

                for window_group in groups.values()

                for policy_outcomes in window_group.values()

                for outcome in policy_outcomes
            )

            manifest = write_outcome_archive(
                args.archive,
                archived,
                metadata,
                expected_rows=evaluated
            )

            print(
                f"\nSaved archive: {args.archive}"
            )

            print(
                f"Archived outcomes: "
                f"{manifest['row_count']:,}"
            )

            print(
                "Configuration fingerprint: "
                f"{manifest['configuration_fingerprint']}"
            )

    print_report(groups)

    elapsed = perf_counter() - started

    print(f"\nTotal evaluations: {evaluated:,}")
    print(f"Runtime: {elapsed:.3f}s")

    if elapsed:
        print(f"Throughput: {evaluated / elapsed:,.2f}/s")

    print(
        f"Execution mode: "
        f"{'reference' if args.reference else 'prepared'}"
    )

    if args.verify_reference:

        assert verified == evaluated

        print(f"Reference comparisons: {verified:,}")

        print("Reference mismatches: 0")

    print("FPT OUTCOME RESEARCH: COMPLETED")


if __name__ == "__main__":
    main()