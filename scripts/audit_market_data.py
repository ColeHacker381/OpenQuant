import argparse

from pathlib import Path
from time import perf_counter

from openquant.market.quality import (
    DatasetQualityError,
    audit_dataset,
    save_audit_report
)


DEFAULT_INPUT = Path(
    "data/market/processed/nq/1s/initial-test"
)

DEFAULT_OUTPUT = Path(
    "data/market/metadata/nq_1s_audit.json"
)


def progress(message):

    print(message, flush=True)


def print_report(report):

    quality = report["quality"]

    duplicates = report["duplicates"]

    print("\n" + "=" * 72)
    print("DATASET SUMMARY")
    print("=" * 72)

    print(f"Files: {report['file_count']:,}")

    print(
        f"Dataset size: "
        f"{report['total_size_bytes'] / 1024**3:.3f} GiB"
    )

    print(
        f"Candles: "
        f"{quality['total_rows']:,}"
    )

    print(
        f"First timestamp: "
        f"{quality['first_timestamp']}"
    )

    print(
        f"Last timestamp: "
        f"{quality['last_timestamp']}"
    )

    print(
        f"Observed UTC dates: "
        f"{report['observed_utc_dates']:,}"
    )

    print(
        f"Unique raw contract symbols: "
        f"{quality['unique_symbols']:,}"
    )

    if quality["minimum_price_ticks"] is not None:

        print(
            f"Lowest price: "
            f"{quality['minimum_price_ticks'] / 4:,.2f}"
        )

    if quality["maximum_price_ticks"] is not None:

        print(
            f"Highest price: "
            f"{quality['maximum_price_ticks'] / 4:,.2f}"
        )

    print(
        f"Total contract volume: "
        f"{quality['total_volume'] or 0:,}"
    )

    print("\n" + "=" * 72)
    print("QUALITY VALIDATION")
    print("=" * 72)

    metrics = {
        "Null rows":
            quality["null_rows"],

        "Invalid OHLC rows":
            quality["invalid_ohlc_rows"],

        "Invalid price rows":
            quality["invalid_price_rows"],

        "Negative volume rows":
            quality["negative_volume_rows"],

        "Zero-volume rows":
            quality["zero_volume_rows"],

        "Invalid instrument identifiers":
            quality["invalid_identifier_rows"],

        "Invalid contract symbols":
            quality["invalid_symbol_rows"],

        "Misaligned timestamps":
            report["misaligned_timestamps"],

        "Duplicate groups":
            duplicates["duplicate_groups"],

        "Excess duplicate rows":
            duplicates["excess_duplicate_rows"],

        "Conflicting duplicate groups":
            duplicates["conflicting_groups"]
    }

    for name, value in metrics.items():

        print(
            f"{name:<36} {value:>15,}"
        )

    print("\n" + "=" * 72)
    print("DATASET PROVENANCE")
    print("=" * 72)

    print(
        "Fingerprint: "
        f"{report['dataset_fingerprint']}"
    )

    print(
        f"DuckDB version: "
        f"{report['execution']['duckdb_version']}"
    )

    if report["warnings"]:

        print("\nWARNINGS")

        for warning in report["warnings"]:

            print(f"  - {warning}")

    if report["issues"]:

        print("\nISSUES")

        for issue in report["issues"]:

            print(f"  - {issue}")

    print("\n" + "=" * 72)

    if report["passed"]:
        print("DATASET STRUCTURAL AUDIT: PASSED")

    else:
        print("DATASET STRUCTURAL AUDIT: FAILED")


def main():

    parser = argparse.ArgumentParser(
        description="Audit historical NQ market data"
    )

    parser.add_argument(
        "--input",

        type=Path,

        default=DEFAULT_INPUT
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

    print("OPENQUANT HISTORICAL MARKET DATA AUDIT")
    print("=" * 72)

    print(f"Input: {args.input}")
    print(f"Threads: {args.threads}")
    print(f"Memory setting: {args.memory_limit}")
    print()

    try:

        report = audit_dataset(
            args.input,

            threads=args.threads,

            memory_limit=args.memory_limit,

            on_progress=progress
        )

    except DatasetQualityError as error:

        print(f"\nAUDIT FAILED: {error}")

        return 1

    destination = save_audit_report(
        report,

        args.output
    )

    print_report(report)

    elapsed = perf_counter() - started

    print(f"Report: {destination}")

    print(f"Runtime: {elapsed:.3f} s")

    if elapsed > 0:

        print(
            f"Overall throughput: "
            f"{report['quality']['total_rows'] / elapsed:,.0f} "
            "candles/s"
        )

    return 0 if report["passed"] else 1


if __name__ == "__main__":

    raise SystemExit(main())