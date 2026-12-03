import argparse
import json
import subprocess
import sys

from pathlib import Path
from time import perf_counter

from openquant.research.cohorts import (
    summarize_cohorts
)

from scripts.fpt_parameters import (
    add_stage_risk_arguments,
    build_stage_risk_policies
)


EXPERIMENTS = {

    "updated_control": (
        "--preset", "updated",
        "--schedule", "control",
        "--regime", "both",
        "--policy", "fixed"
    ),

    "legacy_am_cont": (
        "--preset", "legacy",
        "--schedule", "ny_am",
        "--regime", "continuation",
        "--policy", "fixed"
    ),

    "updated_am_cont": (
        "--preset", "updated",
        "--schedule", "ny_am",
        "--regime", "continuation",
        "--policy", "fixed"
    ),

    "legacy_pm_cont": (
        "--preset", "legacy",
        "--schedule", "ny_pm",
        "--regime", "continuation",
        "--policy", "fixed"
    ),

    "updated_pm_rev": (
        "--preset", "updated",
        "--schedule", "ny_pm",
        "--regime", "reversion",
        "--policy", "adaptive",
        "--capture-bps", "7500"
    ),

    "updated_pm_filtered": (
        "--preset", "updated",
        "--schedule", "ny_pm",
        "--regime", "reversion",
        "--policy", "adaptive",
        "--capture-bps", "7500",
        "--min-fair-ticks", "100",
        "--max-fair-ticks", "200"
    ),

    "legacy_am_large_distance": (
        "--preset", "legacy",
        "--schedule", "ny_am",
        "--regime", "reversion",
        "--policy", "adaptive",
        "--capture-bps", "2500",
        "--min-fair-ticks", "400"
    )
}


def money(value):

    return f"${float(value) / 100:,.2f}"


def percent(value):

    return (
        "N/A"

        if value is None

        else f"{float(value):.2%}"
    )


def number(value):

    return (
        "N/A"

        if value is None

        else f"{float(value):.3f}"
    )


def print_summary(name, stats):

    print("\n" + "=" * 80)

    print(name.upper())

    print("=" * 80)

    print(f"Accounts: {stats['accounts']}")

    print(
        "Funding rate: "
        + percent(stats["funding_rate"])
    )

    print(
        "Payout rate: "
        + percent(stats["payout_rate"])
    )

    print(
        "Payout given funding: "
        + percent(stats["payout_given_funded"])
    )

    print(
        "Stranded accounts: "
        + percent(stats["stranded_rate"])
    )

    print(
        "Positive cash accounts: "
        + percent(stats["positive_cash_rate"])
    )

    print(
        "Terminated accounts: "
        f"{stats['terminated_count']}"
    )

    print(f"Trades: {stats['trades']}")

    print(
        "Executed win rate: "
        + percent(stats["win_rate"])
    )

    print(
        "Profit factor: "
        + number(stats["profit_factor"])
    )

    print(
        "Trading PnL: "
        + money(stats["trading_pnl_cents"])
    )

    print(
        "Total net external cash: "
        + money(stats["net_cash_cents"])
    )

    print(
        "Mean cash per account: "
        + money(stats["expected_cash_cents"])
    )

    print(
        "Median cash per account: "
        + money(stats["median_cash_cents"])
    )

    print(
        "Best cash outcome: "
        + money(stats["best_cash_cents"])
    )

    print(
        "Worst cash outcome: "
        + money(stats["worst_cash_cents"])
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",

        choices=tuple(EXPERIMENTS) + ("all",),

        default="all"
    )

    parser.add_argument(
        "--offsets",

        type=int,

        nargs="+",

        default=[0, 70, 140, 210, 280]
    )

    parser.add_argument(
        "--days",
        type=int,
        default=70
    )

    parser.add_argument(
        "--risk",
        type=int,
        default=104
    )

    parser.add_argument(
        "--trades-per-day",
        type=int,
        default=3
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    parser.add_argument(
        "--fast",
        action="store_true"
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    add_stage_risk_arguments(parser)

    args = parser.parse_args()

    try:

        build_stage_risk_policies(
            default_risk=args.risk,

            evaluation=args.evaluation_risk,

            funded=args.funded_risk,

            live=args.live_risk
        )

    except ValueError as exc:

        parser.error(str(exc))

    if (
        args.days < 1
        or args.risk < 1
        or args.trades_per_day < 1
        or args.threads < 1
    ):

        parser.error("Invalid experiment parameters")

    if len(set(args.offsets)) != len(args.offsets):

        parser.error("Duplicate offsets")

    if any(
        offset < 0 or offset + args.days > 350

        for offset in args.offsets
    ):

        parser.error("Cohort exceeds development partition")

    names = (
        tuple(EXPERIMENTS)

        if args.experiment == "all"

        else (args.experiment,)
    )

    args.output.mkdir(
        parents=True,
        exist_ok=False
    )

    started = perf_counter()

    summaries = {}

    for name in names:

        reports = []

        for offset in args.offsets:

            report_path = (
                args.output
                / f"{name}_{offset}.json"
            )

            log_path = (
                args.output
                / f"{name}_{offset}.txt"
            )

            command = [
                sys.executable,

                "-m",
                "scripts.demo_fpt_execution",

                *EXPERIMENTS[name],

                "--start-offset", str(offset),

                "--days", str(args.days),

                "--risk", str(args.risk),

                "--trades-per-day",
                str(args.trades_per_day),

                "--threads", str(args.threads),

                "--report", str(report_path)
            ]

            for stage in (
                "evaluation",
                "funded",
                "live"
            ):

                amount = getattr(
                    args,
                    f"{stage}_risk"
                )

                if amount is not None:

                    command.extend([
                        f"--{stage}-risk",
                        str(amount)
                    ])

            if args.fast:

                command.append("--fast")

            print(
                f"Running {name} | offset={offset}",
                flush=True
            )

            with log_path.open("x") as log:

                completed = subprocess.run(
                    command,

                    stdout=log,

                    stderr=subprocess.STDOUT
                )

            if completed.returncode != 0:

                raise RuntimeError(
                    f"Experiment failed; see {log_path}"
                )

            with report_path.open() as source:

                report = json.load(source)

            reports.append(report)

            print(
                f"  {report['stage']} | "
                f"{report['viability']} | "
                f"Cash: "
                f"{money(report['net_external_cash_cents'])}",
                flush=True
            )

        stats = summarize_cohorts(reports)

        summaries[name] = stats

        print_summary(name, stats)

    print("\nFINAL EXPERIMENT COMPARISON")

    print("=" * 100)

    print(
        f"{'Experiment':<30}"
        f"{'Funded':>10}"
        f"{'Paid':>10}"
        f"{'Stranded':>12}"
        f"{'Cash/account':>16}"
    )

    for name, stats in summaries.items():

        print(
            f"{name:<30}"
            f"{percent(stats['funding_rate']):>10}"
            f"{percent(stats['payout_rate']):>10}"
            f"{percent(stats['stranded_rate']):>12}"
            f"{money(stats['expected_cash_cents']):>16}"
        )

    print(
        f"\nRuntime: "
        f"{perf_counter() - started:.3f}s"
    )

    print(f"Reports saved: {args.output}")

    print("FPT COHORT RESEARCH: COMPLETED")


if __name__ == "__main__":

    main()