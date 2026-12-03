import argparse
import sqlite3

from contextlib import closing
from pathlib import Path

from openquant.research.outcome_archive import (
    verify_outcome_archive
)


SUMMARY_QUERY = """
SELECT
    window,
    regime,
    policy,

    COUNT(*) AS attempts,

    SUM(
        CASE WHEN status = 'closed' THEN 1 ELSE 0 END
    ) AS closed,

    ROUND(
        100.0 * SUM(
            CASE WHEN net_pnl_cents > 0 THEN 1 ELSE 0 END
        )
        / NULLIF(COUNT(net_pnl_cents), 0),
        2
    ) AS win_pct,

    ROUND(
        AVG(net_pnl_cents) / 100.0,
        2
    ) AS expectancy,

    ROUND(
        SUM(
            CASE WHEN net_pnl_cents > 0
                THEN net_pnl_cents ELSE 0 END
        ) * 1.0
        /
        NULLIF(
            ABS(SUM(
                CASE WHEN net_pnl_cents < 0
                    THEN net_pnl_cents ELSE 0 END
            )),
            0
        ),
        3
    ) AS profit_factor,

    ROUND(
        AVG(
            net_pnl_cents * 1.0
            / NULLIF(initial_risk_cents, 0)
        ),
        4
    ) AS mean_r

FROM outcomes

GROUP BY window, regime, policy

ORDER BY window, regime, policy
"""


DISTANCE_QUERY = """
WITH grouped AS (
    SELECT
        window,
        policy,
        status,
        net_pnl_cents,

        CASE

            WHEN toward_fair_ticks < 40
                THEN '01: 0-10 pts'

            WHEN toward_fair_ticks < 100
                THEN '02: 10-25 pts'

            WHEN toward_fair_ticks < 200
                THEN '03: 25-50 pts'

            WHEN toward_fair_ticks < 400
                THEN '04: 50-100 pts'

            ELSE '05: 100+ pts'

        END AS distance_bucket

    FROM outcomes

    WHERE regime = 'reversion'
)

SELECT
    window,
    policy,
    distance_bucket,

    COUNT(*) AS attempts,

    COUNT(net_pnl_cents) AS closed,

    ROUND(
        AVG(net_pnl_cents) / 100.0,
        2
    ) AS expectancy,

    ROUND(
        100.0 * SUM(
            CASE WHEN net_pnl_cents > 0 THEN 1 ELSE 0 END
        )
        / NULLIF(COUNT(net_pnl_cents), 0),
        2
    ) AS win_pct

FROM grouped

GROUP BY window, policy, distance_bucket

ORDER BY window, policy, distance_bucket
"""


def print_query(connection, query):

    cursor = connection.execute(query)

    headers = [
        item[0]
        for item in cursor.description
    ]

    rows = cursor.fetchall()

    widths = [
        max(
            len(header),
            max(
                (len(str(row[index])) for row in rows),
                default=0
            )
        )
        for index, header in enumerate(headers)
    ]

    print(
        " | ".join(
            header.ljust(width)
            for header, width in zip(headers, widths)
        )
    )

    print("-+-".join("-" * width for width in widths))

    for row in rows:

        print(
            " | ".join(
                str(value).ljust(width)
                for value, width in zip(row, widths)
            )
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("archive", type=Path)

    parser.add_argument(
        "--by-distance",
        action="store_true"
    )

    args = parser.parse_args()

    manifest = verify_outcome_archive(
        args.archive
    )

    metadata = manifest["configuration"]

    print("OPENQUANT OUTCOME ARCHIVE")
    print("=" * 80)

    print(f"Rows: {manifest['row_count']:,}")
    print(f"Partition: {metadata['partition']}")
    print(f"Preset: {metadata['preset']}")
    print(f"Schedule: {metadata['schedule']}")

    print(
        f"Dates: "
        f"{len(metadata['trading_dates'])}"
    )

    print(
        f"Configuration: "
        f"{manifest['configuration_fingerprint']}"
    )

    print("Archive integrity: PASSED\n")

    uri = (
        args.archive.resolve().as_uri()
        + "?mode=ro"
    )

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as connection:

        query = (
            DISTANCE_QUERY
            if args.by_distance
            else SUMMARY_QUERY
        )

        print_query(connection, query)


if __name__ == "__main__":
    main()