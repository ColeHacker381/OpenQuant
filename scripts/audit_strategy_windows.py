import argparse

from collections import Counter, defaultdict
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

from openquant.strategy import (
    SignalIntent,
    generate_opportunities
)

from openquant.execution import TradeDirection


class SmokeStrategy:

    """
    Emit one deterministic signal per window.

    This validates the strategy interface.
    It is not Fair Price Theory.
    """

    def on_window_start(self, window):

        self.emitted = False

    def on_bar(self, snapshot):

        if self.emitted:

            return None

        if snapshot.fair_price_ticks is None:

            return None

        self.emitted = True

        return SignalIntent(
            direction=TradeDirection.LONG,

            stop_distance_ticks=100,

            target_distance_ticks=152
        )

    def on_window_end(self, window):

        pass


def audit_session(
    session,
    measurements,
    counters
):

    full = session.history(
        BarInterval.SECOND_1,

        window=SessionWindow.FULL_SESSION
    )

    source = full.bars

    segments = session.window_segments(
        SessionWindow.FULL_SESSION
    )

    for schedule in (
        FOUR_WINDOW_SCHEDULE,
        CONTROL_SCHEDULE
    ):

        windows = resolve_schedule(
            session.trading_date,
            schedule
        )

        for window in windows:

            name = window.name

            counters[name]["scheduled"] += 1

            if not window_within_schedule(
                window,
                segments
            ):

                counters[name]["outside_schedule"] += 1

                continue

            history = extract_window_history(
                window,
                session.symbol,
                source
            )

            counters[name]["eligible"] += 1

            if history.opening_bar is None:

                counters[name]["missing_open"] += 1

            if not history.bars:

                counters[name]["empty"] += 1

            signals = generate_opportunities(
                history,

                SmokeStrategy()
            )

            for signal in signals:

                assert (
                    window.start
                    < signal.submitted_at
                    < window.end
                )

                assert signal.exit_deadline == (
                    window.end
                )

                assert history.fair_price_at(
                    signal.submitted_at
                ) is not None

            counters[name]["signals"] += len(
                signals
            )

            measurements[name].append({
                "date": session.trading_date,

                "symbol": session.symbol,

                "coverage": history.coverage_ratio,

                "observed": history.observed_seconds,

                "expected": window.expected_seconds,

                "volume": history.total_volume,

                "fair_price_ticks": (
                    history.fair_price_at(window.end)
                )
            })


def print_summary(measurements, counters):

    for spec in (
        *FOUR_WINDOW_SCHEDULE,
        *CONTROL_SCHEDULE
    ):

        name = spec.name

        counts = counters[name]

        records = measurements[name]

        print("\n" + "=" * 72)

        print(name.upper())

        print("=" * 72)

        print(
            f"Scheduled windows: "
            f"{counts['scheduled']:,}"
        )

        print(
            f"Eligible windows: "
            f"{counts['eligible']:,}"
        )

        print(
            f"Outside exchange schedule: "
            f"{counts['outside_schedule']:,}"
        )

        print(
            f"Missing exact opening second: "
            f"{counts['missing_open']:,}"
        )

        print(
            f"Empty windows: "
            f"{counts['empty']:,}"
        )

        print(
            f"Smoke strategy signals: "
            f"{counts['signals']:,}"
        )

        if not records:

            continue

        print(
            f"Observed candles: "
            f"{sum(r['observed'] for r in records):,}"
        )

        print(
            f"Expected seconds: "
            f"{sum(r['expected'] for r in records):,}"
        )

        print(
            f"Median volume: "
            f"{median(r['volume'] for r in records):,.0f}"
        )

        print(
            f"Median coverage: "
            f"{median(r['coverage'] for r in records):.2%}"
        )

        worst = min(
            records,
            key=lambda r: r["coverage"]
        )

        print(
            f"Lowest coverage: "
            f"{worst['coverage']:.2%} "
            f"on {worst['date']}"
        )

        sample = next(
            (
                record
                for record in records

                if record["fair_price_ticks"]
                is not None
            ),
            None
        )

        if sample is not None:

            print(
                f"Sample fair price: "
                f"{sample['fair_price_ticks'] / 4:,.2f}"
                f" | {sample['date']}"
                f" | {sample['symbol']}"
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

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error("Limit must be positive")

    started = perf_counter()

    counters = defaultdict(Counter)

    measurements = defaultdict(list)

    print("OPENQUANT STRATEGY WINDOW AUDIT")

    print("=" * 72)

    print(
        "Four 90-minute windows plus "
        "original NY AM control"
    )

    print("All opening times fixed in Eastern Time")

    print("Development partition only")

    with HistoricalDataset.open(
        threads=args.threads,
        cache_size=4
    ) as dataset:

        dates = dataset.partitions().development

        if args.limit is not None:

            dates = dates[:args.limit]

        print(f"Trading dates: {len(dates):,}")

        print(
            f"Dataset: {dataset.dataset_fingerprint}"
        )

        print(
            f"Index: {dataset.index_fingerprint}"
        )

        for index, trading_date in enumerate(
            dates,
            start=1
        ):

            session = dataset.get_session(
                trading_date
            )

            audit_session(
                session,
                measurements,
                counters
            )

            if index % 25 == 0 or index == len(dates):

                print(
                    f"Processed {index}/{len(dates)} dates",

                    flush=True
                )

    print_summary(
        measurements,
        counters
    )

    print(
        f"\nTotal runtime: "
        f"{perf_counter() - started:.3f}s"
    )

    print("\nSTRATEGY WINDOW AUDIT: COMPLETED")


if __name__ == "__main__":

    main()