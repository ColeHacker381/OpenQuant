import argparse

from datetime import date
from time import perf_counter
from zoneinfo import ZoneInfo

from openquant.market import (
    HistoricalDataset,
    SessionWindow,
    BarInterval
)


NEW_YORK = ZoneInfo("America/New_York")


def print_series(series):

    print(
        f"\n{series.interval.name}: "
        f"{len(series):,} candles"
    )

    print(
        f"Total volume: "
        f"{series.total_volume:,}"
    )

    print(
        f"{'Time ET':<12}"
        f"{'Open':>12}"
        f"{'High':>12}"
        f"{'Low':>12}"
        f"{'Close':>12}"
        f"{'Volume':>10}"
        f"{'Seconds':>10}"
    )

    print("-" * 80)

    for bar, observed in zip(
        series.bars[:5],
        series.observed_seconds[:5]
    ):

        timestamp = bar.timestamp.astimezone(
            NEW_YORK
        )

        print(
            f"{timestamp:%H:%M:%S}    "
            f"{bar.open_ticks / 4:>12.2f}"
            f"{bar.high_ticks / 4:>12.2f}"
            f"{bar.low_ticks / 4:>12.2f}"
            f"{bar.close_ticks / 4:>12.2f}"
            f"{bar.volume:>10,}"
            f"{observed:>10,}"
        )


def main():

    parser = argparse.ArgumentParser(
        description="Inspect historical NQ sessions"
    )

    parser.add_argument(
        "--date",
        type=date.fromisoformat
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    parser.add_argument(
        "--window",
        choices=[
            window.value
            for window in SessionWindow
        ],
        default=SessionWindow.RESEARCH.value
    )

    args = parser.parse_args()

    started = perf_counter()

    print("OPENQUANT HISTORICAL SESSION INSPECTOR")
    print("=" * 80)

    with HistoricalDataset.open(
        threads=args.threads
    ) as dataset:

        print(
            f"Dataset ready in "
            f"{perf_counter() - started:.3f} s"
        )

        print(
            f"Available sessions: "
            f"{len(dataset.ready_dates):,}"
        )

        partitions = dataset.partitions()

        print("\nCHRONOLOGICAL PARTITIONS")

        for name, dates in (
            ("Development", partitions.development),
            ("Validation", partitions.validation),
            ("Holdout", partitions.holdout)
        ):

            print(
                f"{name:<15} "
                f"{len(dates):>4} sessions "
                f"| {dates[0]} to {dates[-1]}"
            )

        trading_date = (
            args.date
            if args.date is not None
            else partitions.development[0]
        )

        session = dataset.get_session(
            trading_date
        )

        window = SessionWindow(args.window)

        print("\nSESSION DETAILS")
        print("=" * 80)

        print(f"Date: {session.trading_date}")

        print(f"Contract: {session.symbol}")

        print(
            f"Instrument ID: "
            f"{session.instrument_id}"
        )

        print(f"Rollover: {session.rollover}")

        print(
            "Fair price: "
            f"{float(session.fair_price_at(session.research_end)):,.2f}"
        )

        print(f"Window: {window.value}")

        for interval in (
            BarInterval.SECOND_1,
            BarInterval.MINUTE_1,
            BarInterval.MINUTE_5,
            BarInterval.MINUTE_15
        ):

            query_started = perf_counter()

            series = session.history(
                interval,
                window=window
            )

            elapsed = (
                perf_counter() - query_started
            )

            print_series(series)

            print(
                f"Retrieval / aggregation: "
                f"{elapsed:.4f} s"
            )

        coverage = session.coverage(
            window=window
        )

        print("\nCOVERAGE DIAGNOSTICS")
        print("=" * 80)

        print(
            f"Expected seconds: "
            f"{coverage.expected_seconds:,}"
        )

        print(
            f"Observed seconds: "
            f"{coverage.observed_seconds:,}"
        )

        print(
            f"Unobserved seconds: "
            f"{coverage.missing_seconds:,}"
        )

        print(
            f"Observed coverage: "
            f"{coverage.coverage_ratio:.2%}"
        )

        print(
            f"Separate gaps: "
            f"{coverage.gap_count:,}"
        )

        if coverage.longest_gap is not None:

            gap = coverage.longest_gap

            print(
                f"Longest gap: "
                f"{gap.missing_seconds:,} seconds"
            )

            print(f"Gap start: {gap.start}")

            print(f"Gap end:   {gap.end}")

    print(
        f"\nTotal runtime: "
        f"{perf_counter() - started:.3f} s"
    )


if __name__ == "__main__":

    main()