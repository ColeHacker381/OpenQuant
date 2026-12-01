import json

from pathlib import Path

import duckdb


INDEX_PATH = Path(
    "data/market/metadata/nq_session_index.json"
)

DATASET_PATH = Path(
    "data/market/processed/nq/1s/initial-test"
)


GAP_QUERY = """
WITH selected AS (

    SELECT "timestamp"

    FROM bars

    WHERE publisher_id = ?
      AND instrument_id = ?
      AND symbol = ?
      AND "timestamp" >= CAST(? AS TIMESTAMPTZ)
      AND "timestamp" < CAST(? AS TIMESTAMPTZ)

),

ordered AS (

    SELECT
        "timestamp",

        LAG("timestamp") OVER (
            ORDER BY "timestamp"
        ) AS previous_timestamp

    FROM selected

)

SELECT
    previous_timestamp,

    "timestamp" AS next_timestamp,

    DATE_DIFF(
        'second',
        previous_timestamp,
        "timestamp"
    ) - 1 AS missing_seconds

FROM ordered

WHERE previous_timestamp IS NOT NULL

  AND DATE_DIFF(
      'second',
      previous_timestamp,
      "timestamp"
  ) > 1

ORDER BY missing_seconds DESC, previous_timestamp

LIMIT 5
"""


def main():

    index = json.loads(
        INDEX_PATH.read_text()
    )

    ready = [
        session

        for session in index["sessions"]

        if session["status"] == "ready"
    ]

    worst = sorted(
        ready,

        key=lambda session: (
            session["research_coverage_ratio"]
        )
    )[:10]

    files = sorted(
        str(path)

        for path in DATASET_PATH.rglob("*.parquet")
    )

    connection = duckdb.connect(
        database=":memory:"
    )

    try:

        connection.execute(
            "SET TimeZone = 'UTC'"
        )

        connection.read_parquet(
            files,
            hive_partitioning=False
        ).create_view("bars")

        print("OPENQUANT SESSION COVERAGE DIAGNOSTICS")
        print("=" * 80)

        for session in worst:

            print(
                f"\n{session['trading_date']} "
                f"{session['symbol']}"
            )

            print(
                "Coverage: "
                f"{session['research_coverage_ratio']:.2%}"
            )

            print(
                f"Candles: "
                f"{session['research_candles']:,}"
            )

            print(
                "First candle: "
                f"{session['first_research_timestamp']}"
            )

            print(
                "Last candle: "
                f"{session['last_research_timestamp']}"
            )

            gaps = connection.execute(
                GAP_QUERY,

                [
                    session["publisher_id"],
                    session["instrument_id"],
                    session["symbol"],
                    session["research_start"],
                    session["research_end"]
                ]
            ).fetchall()

            print("Largest internal gaps:")

            for before, after, missing in gaps:

                print(
                    f"  {before} -> {after} "
                    f"| {missing:,} missing seconds"
                )

    finally:

        connection.close()


if __name__ == "__main__":

    main()