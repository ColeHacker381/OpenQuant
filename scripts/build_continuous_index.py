import argparse
import json

from pathlib import Path
from statistics import median
from time import perf_counter

from openquant.market.continuous import (
    build_continuous_index
)

from openquant.market.quality import (
    save_audit_report
)


DEFAULT_INPUT = Path(
    "data/market/processed/nq/1s/initial-test"
)

DEFAULT_AUDIT = Path(
    "data/market/metadata/nq_1s_audit.json"
)

DEFAULT_OUTPUT = Path(
    "data/market/metadata/nq_session_index.json"
)


def print_summary(index):

    sessions = index["sessions"]

    ready = [
        record
        for record in sessions
        if record["status"] == "ready"
    ]

    print("\n" + "=" * 72)
    print("SESSION INDEX SUMMARY")
    print("=" * 72)

    print(
        f"Scheduled futures sessions: "
        f"{index['total_sessions']:,}"
    )

    print(
        f"Research-ready sessions: "
        f"{index['ready_sessions']:,}"
    )

    print(
        f"Assigned candles: "
        f"{index['assigned_candles']:,}"
    )

    print(
        f"Unassigned candles: "
        f"{index['unassigned_candles']:,}"
    )

    print(
        f"Contract switches: "
        f"{index['rollover_count']:,}"
    )

    print("\nSESSION STATUS")

    for status, count in sorted(
        index["status_counts"].items()
    ):

        print(f"{status:<35} {count:>8,}")

    if ready:

        research_candles = [
            record["research_candles"]
            for record in ready
        ]

        coverage = [
            record["research_coverage_ratio"]
            for record in ready
        ]

        print("\nRESEARCH COVERAGE")

        print(
            f"First ready date: "
            f"{ready[0]['trading_date']}"
        )

        print(
            f"Last ready date: "
            f"{ready[-1]['trading_date']}"
        )

        print(
            f"Median morning candles: "
            f"{median(research_candles):,.0f}"
        )

        print(
            f"Median observed second coverage: "
            f"{median(coverage):.2%}"
        )

        print(
            f"Minimum observed second coverage: "
            f"{min(coverage):.2%}"
        )

    print("\n" + "=" * 72)
    print("CONTRACT SWITCHES")
    print("=" * 72)

    for record in sessions:

        if record["rollover"]:

            print(
                f"{record['trading_date']} "
                f"{record['rolled_from']:>6} -> "
                f"{record['symbol']:<6} "
                f"| Prior volume: "
                f"{record['previous_session_volume']:,}"
            )

    print("\n" + "=" * 72)
    print("SAMPLE FAIR PRICE REFERENCES")
    print("=" * 72)

    examples = ready[:3] + ready[-3:]

    for record in examples:

        print(
            f"{record['trading_date']} "
            f"{record['symbol']:<6} "
            f"| Fair price: "
            f"{record['fair_price_ticks'] / 4:,.2f} "
            f"| Candles: "
            f"{record['research_candles']:,}"
        )

    if index["missing_sessions"]:

        print("\nSCHEDULED SESSIONS WITHOUT DATA")

        for trading_date in index["missing_sessions"]:

            print(f"  {trading_date}")

    if index["unassigned_coverage"]:

        print("\nCANDLES OUTSIDE SCHEDULE")

        for record in index["unassigned_coverage"][:20]:

            print(
                f"{record['utc_date']} "
                f"| Candles: {record['candle_count']:,} "
                f"| {record['first_timestamp']} "
                f"to {record['last_timestamp']}"
            )

    print("\n" + "=" * 72)
    print("PROVENANCE")
    print("=" * 72)

    print(
        f"Dataset fingerprint: "
        f"{index['dataset_fingerprint']}"
    )

    print(
        f"Index fingerprint: "
        f"{index['index_fingerprint']}"
    )

    print(
        f"Calendar version: "
        f"{index['calendar']['version']}"
    )

    print(
        "Calendar corrections: "
        f"{index['calendar']['override_version']}"
    )

    print(
        f"Rollover policy: "
        f"{index['rollover_policy']}"
    )

    print()

    if index["calendar_review_required"]:

        print("SESSION INDEX: REVIEW REQUIRED")

    else:

        print("SESSION INDEX: INITIAL CHECKS PASSED")


def main():

    parser = argparse.ArgumentParser(
        description="Build the continuous NQ session index"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--audit",
        type=Path,
        default=DEFAULT_AUDIT
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--memory-limit",
        default="2GB"
    )

    args = parser.parse_args()

    started = perf_counter()

    audit = json.loads(
        args.audit.read_text(encoding="utf-8")
    )

    print("OPENQUANT CONTINUOUS CONTRACT INDEX")
    print("=" * 72)

    index = build_continuous_index(
        args.input,
        audit,

        threads=args.threads,
        memory_limit=args.memory_limit,

        on_progress=lambda message: print(
            message,
            flush=True
        )
    )

    destination = save_audit_report(
        index,
        args.output
    )

    print_summary(index)

    print(f"\nIndex: {destination}")

    print(
        f"Runtime: "
        f"{perf_counter() - started:.3f} s"
    )

    return (
        1
        if index["calendar_review_required"]
        else 0
    )


if __name__ == "__main__":

    raise SystemExit(main())