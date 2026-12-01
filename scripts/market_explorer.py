import argparse

from datetime import date

import matplotlib.pyplot as plt

from openquant.market import (
    HistoricalDataset,
    SessionWindow,
    BarInterval
)

from openquant.market.visualization import (
    MarketExplorer,
    ExplorerState
)


INTERVAL_MAP = {
    "1s": BarInterval.SECOND_1,
    "1m": BarInterval.MINUTE_1,
    "5m": BarInterval.MINUTE_5,
    "15m": BarInterval.MINUTE_15,
    "1h": BarInterval.HOUR_1
}


def main():

    parser = argparse.ArgumentParser(
        description="OpenQuant historical market explorer"
    )

    parser.add_argument(
        "--date",
        type=date.fromisoformat
    )

    parser.add_argument(
        "--partition",

        choices=(
            "development",
            "validation"
        ),

        default="development"
    )

    parser.add_argument(
        "--interval",
        choices=tuple(INTERVAL_MAP),
        default="1m"
    )

    parser.add_argument(
        "--window",

        choices=[
            value.value
            for value in SessionWindow
        ],

        default="research"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    parser.add_argument(
        "--gap-threshold",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if args.gap_threshold < 1:

        parser.error(
            "Gap threshold must be positive"
        )

    with HistoricalDataset.open(
        threads=args.threads
    ) as dataset:

        partitions = dataset.partitions()

        dates = getattr(
            partitions,
            args.partition
        )

        trading_date = (
            args.date
            if args.date is not None
            else dates[0]
        )

        if trading_date not in dates:

            parser.error(
                f"{trading_date} is outside the "
                f"{args.partition} partition"
            )

        state = ExplorerState(
            dates=dates,

            position=dates.index(trading_date),

            interval=INTERVAL_MAP[
                args.interval
            ],

            window=SessionWindow(
                args.window
            )
        )

        explorer = MarketExplorer(
            dataset,
            state,

            gap_threshold=args.gap_threshold
        )

        print("OPENQUANT MARKET EXPLORER")
        print("=" * 72)

        print(
            f"Partition: {args.partition}"
        )

        print(
            f"Available sessions: {len(dates)}"
        )

        print(
            f"Initial date: {trading_date}"
        )

        print("Retrospective research viewer")

        plt.show()


if __name__ == "__main__":

    main()