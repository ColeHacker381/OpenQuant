import argparse

from math import ceil
from statistics import median
from time import perf_counter

from openquant.market import (
    HistoricalDataset,
    BarInterval
)


AGGREGATION_INTERVALS = (
    BarInterval.MINUTE_1,
    BarInterval.MINUTE_5,
    BarInterval.MINUTE_15
)


def validate_aggregation(source, aggregate):

    if not len(source):
        raise AssertionError("Empty research session")

    if not len(aggregate):
        raise AssertionError("Empty aggregate series")

    checks = (
        (
            source.total_volume
            == aggregate.total_volume,

            "Volume mismatch"
        ),

        (
            len(source)
            == sum(aggregate.observed_seconds),

            "Observed-second count mismatch"
        ),

        (
            source.bars[0].open_ticks
            == aggregate.bars[0].open_ticks,

            "Opening price mismatch"
        ),

        (
            source.bars[-1].close_ticks
            == aggregate.bars[-1].close_ticks,

            "Closing price mismatch"
        ),

        (
            max(bar.high_ticks for bar in source)
            == max(bar.high_ticks for bar in aggregate),

            "Session high mismatch"
        ),

        (
            min(bar.low_ticks for bar in source)
            == min(bar.low_ticks for bar in aggregate),

            "Session low mismatch"
        )
    )

    for passed, message in checks:

        if not passed:

            raise AssertionError(message)


def benchmark_session(session):

    started = perf_counter()

    seconds = session.history(
        BarInterval.SECOND_1
    )

    retrieval_time = (
        perf_counter() - started
    )

    aggregation_times = {}

    aggregated_counts = {}

    for interval in AGGREGATION_INTERVALS:

        started = perf_counter()

        series = session.history(interval)

        aggregation_times[interval.name] = (
            perf_counter() - started
        )

        validate_aggregation(
            seconds,
            series
        )

        aggregated_counts[interval.name] = (
            len(series)
        )

    started = perf_counter()

    cached = session.history(
        BarInterval.MINUTE_1
    )

    cache_time = (
        perf_counter() - started
    )

    if cached is not session.history(
        BarInterval.MINUTE_1
    ):

        raise AssertionError(
            "Cache identity mismatch"
        )

    coverage = session.coverage()

    if coverage.observed_seconds != len(seconds):

        raise AssertionError(
            "Coverage count mismatch"
        )

    longest_gap = (
        coverage.longest_gap.missing_seconds

        if coverage.longest_gap is not None

        else 0
    )

    return {
        "date": session.trading_date,

        "symbol": session.symbol,

        "seconds": len(seconds),

        "volume": seconds.total_volume,

        "retrieval_seconds": retrieval_time,

        "aggregation_seconds": aggregation_times,

        "aggregated_counts": aggregated_counts,

        "cache_seconds": cache_time,

        "coverage": coverage.coverage_ratio,

        "longest_gap": longest_gap,

        "expected_minutes": (
            coverage.expected_seconds // 60
        ),

        "rollover": session.rollover
    }


def percentile(values, probability):

    ordered = sorted(values)

    if not ordered:

        raise ValueError("Empty measurement list")

    index = max(
        0,

        ceil(len(ordered) * probability) - 1
    )

    return ordered[index]


def print_timing(name, values):

    print(
        f"{name:<25}"
        f"{median(values) * 1000:>12.3f}"
        f"{percentile(values, 0.95) * 1000:>12.3f}"
        f"{max(values) * 1000:>12.3f}"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Benchmark OpenQuant market data"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    parser.add_argument(
        "--limit",
        type=int
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error(
            "Limit must be positive"
        )

    started = perf_counter()

    print("OPENQUANT MARKET DATA BENCHMARK")
    print("=" * 80)

    with HistoricalDataset.open(
        threads=args.threads,
        cache_size=4
    ) as dataset:

        initialization = (
            perf_counter() - started
        )

        dates = dataset.partitions().development

        if args.limit is not None:

            dates = dates[:args.limit]

        print(
            f"Dataset initialization: "
            f"{initialization:.3f} s"
        )

        print(
            f"Development sessions: {len(dates)}"
        )

        print(
            f"Dataset fingerprint: "
            f"{dataset.dataset_fingerprint}"
        )

        print(
            f"Index fingerprint: "
            f"{dataset.index_fingerprint}"
        )

        measurements = []

        processing_started = perf_counter()

        for index, trading_date in enumerate(
            dates,
            start=1
        ):

            session = dataset.get_session(
                trading_date
            )

            result = benchmark_session(session)

            measurements.append(result)

            if (
                index % 25 == 0
                or index == len(dates)
            ):

                print(
                    f"Processed {index}/{len(dates)} "
                    "sessions",

                    flush=True
                )

        processing_time = (
            perf_counter() - processing_started
        )

    total_seconds = sum(
        item["seconds"]
        for item in measurements
    )

    total_volume = sum(
        item["volume"]
        for item in measurements
    )

    empty_minutes = sum(
        item["expected_minutes"]
        - item["aggregated_counts"]["MINUTE_1"]

        for item in measurements
    )

    print("\n" + "=" * 80)
    print("DATA VALIDATION")
    print("=" * 80)

    print(
        f"Sessions validated: "
        f"{len(measurements):,}"
    )

    print(
        f"One-second candles: "
        f"{total_seconds:,}"
    )

    print(
        f"Total morning volume: "
        f"{total_volume:,}"
    )

    for interval in AGGREGATION_INTERVALS:

        count = sum(
            item["aggregated_counts"][interval.name]

            for item in measurements
        )

        print(
            f"{interval.name:<20}: "
            f"{count:,}"
        )

    print(
        f"Entirely unobserved minutes: "
        f"{empty_minutes:,}"
    )

    print("OHLC validation: PASSED")
    print("Volume conservation: PASSED")
    print("Observed-second accounting: PASSED")
    print("Cache consistency: PASSED")

    print("\n" + "=" * 80)
    print("PERFORMANCE")
    print("=" * 80)

    print(
        f"{'Operation':<25}"
        f"{'Median ms':>12}"
        f"{'P95 ms':>12}"
        f"{'Max ms':>12}"
    )

    print("-" * 61)

    print_timing(
        "Second retrieval",

        [
            item["retrieval_seconds"]
            for item in measurements
        ]
    )

    for interval in AGGREGATION_INTERVALS:

        print_timing(
            interval.name,

            [
                item["aggregation_seconds"][
                    interval.name
                ]

                for item in measurements
            ]
        )

    print_timing(
        "Cached minute retrieval",

        [
            item["cache_seconds"]
            for item in measurements
        ]
    )

    print(
        f"\nProcessing runtime: "
        f"{processing_time:.3f} s"
    )

    print(
        f"Sessions per second: "
        f"{len(measurements) / processing_time:,.2f}"
    )

    print(
        f"End-to-end candles/s: "
        f"{total_seconds / processing_time:,.0f}"
    )

    print("\n" + "=" * 80)
    print("COVERAGE")
    print("=" * 80)

    print(
        f"Median coverage: "
        f"{median(item['coverage'] for item in measurements):.2%}"
    )

    worst = min(
        measurements,

        key=lambda item: item["coverage"]
    )

    print(
        f"Lowest coverage: "
        f"{worst['coverage']:.2%} "
        f"on {worst['date']}"
    )

    longest = max(
        measurements,

        key=lambda item: item["longest_gap"]
    )

    print(
        f"Longest gap: "
        f"{longest['longest_gap']} seconds "
        f"on {longest['date']}"
    )

    print(
        f"\nTotal runtime: "
        f"{perf_counter() - started:.3f} s"
    )

    print("\nMARKET DATA BENCHMARK: PASSED")


if __name__ == "__main__":

    main()