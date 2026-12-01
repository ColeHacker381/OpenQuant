import json

from collections import defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from .exchange_calendar import (
    ExchangeSession,
    build_exchange_sessions
)

from .quality import (
    discover_parquet_files,
    file_checksum,
    dataset_fingerprint
)

from .calendar_overrides import (
    CALENDAR_OVERRIDE_VERSION,
    CALENDAR_SOURCES
)


INDEX_SCHEMA_VERSION = 1

ROLLOVER_POLICY = "previous_session_volume_v1"


class ContinuousIndexError(ValueError):
    pass


def contract_identity(record: dict) -> tuple:

    return (
        record["publisher_id"],
        record["instrument_id"],
        record["symbol"]
    )


def build_segment_table(
    sessions: tuple[ExchangeSession, ...]
) -> pd.DataFrame:

    records = []

    for session in sessions:

        for start, end in session.segments:

            records.append({
                "session_date": session.trading_date,
                "segment_start": start,
                "segment_end": end,
                "research_start": session.research_start,
                "research_end": session.research_end
            })

    if not records:

        raise ContinuousIndexError(
            "No exchange trading segments"
        )

    table = pd.DataFrame(records)

    for column in (
        "segment_start",
        "segment_end",
        "research_start",
        "research_end"
    ):

        table[column] = pd.to_datetime(
            table[column],
            utc=True
        )

    return table

SESSION_VOLUME_QUERY = """
SELECT
    CAST(s.session_date AS DATE) AS trading_date,

    b.publisher_id,
    b.instrument_id,
    b.symbol,

    COUNT(*) AS candle_count,

    SUM(b.volume) AS total_volume,

    MIN(b."timestamp") AS first_timestamp,
    MAX(b."timestamp") AS last_timestamp,

    COUNT(*) FILTER (
        WHERE
            b."timestamp" >= s.research_start
            AND b."timestamp" < s.research_end
    ) AS research_candles,

    MIN(b."timestamp") FILTER (
        WHERE
            b."timestamp" >= s.research_start
            AND b."timestamp" < s.research_end
    ) AS first_research_timestamp,

    MAX(b."timestamp") FILTER (
        WHERE
            b."timestamp" >= s.research_start
            AND b."timestamp" < s.research_end
    ) AS last_research_timestamp,

    MAX(b.open_ticks) FILTER (
        WHERE b."timestamp" = s.research_start
    ) AS fair_price_ticks

FROM bars AS b

JOIN segments AS s
    ON b."timestamp" >= s.segment_start
    AND b."timestamp" < s.segment_end

GROUP BY
    s.session_date,
    b.publisher_id,
    b.instrument_id,
    b.symbol

ORDER BY
    s.session_date,
    b.symbol,
    b.publisher_id,
    b.instrument_id
"""


UNASSIGNED_QUERY = """
SELECT
    CAST(b."timestamp" AS DATE) AS utc_date,
    COUNT(*) AS candle_count,
    MIN(b."timestamp") AS first_timestamp,
    MAX(b."timestamp") AS last_timestamp

FROM bars AS b

LEFT JOIN segments AS s
    ON b."timestamp" >= s.segment_start
    AND b."timestamp" < s.segment_end

WHERE s.session_date IS NULL

GROUP BY utc_date

ORDER BY utc_date
"""

def fetch_records(connection, query) -> list[dict]:

    cursor = connection.execute(query)

    columns = [
        column[0]
        for column in cursor.description
    ]

    return [
        dict(zip(columns, row))
        for row in cursor.fetchall()
    ]


def aggregate_session_volume(
    files: tuple[Path, ...],
    sessions: tuple[ExchangeSession, ...],
    expected_rows: int,
    *,
    threads: int = 4,
    memory_limit: str = "2GB"
) -> tuple[list[dict], list[dict]]:

    segment_table = build_segment_table(
        sessions
    )

    with TemporaryDirectory(
        prefix="openquant-sessions-"
    ) as temporary:

        connection = duckdb.connect(
            database=":memory:",

            config={
                "threads": str(threads),
                "memory_limit": memory_limit,
                "temp_directory": temporary
            }
        )

        try:

            connection.execute(
                "SET TimeZone = 'UTC'"
            )

            connection.read_parquet(
                [str(path) for path in files],
                hive_partitioning=False
            ).create_view("bars")

            connection.register(
                "segments",
                segment_table
            )

            volume = fetch_records(
                connection,
                SESSION_VOLUME_QUERY
            )

            assigned_rows = sum(
                record["candle_count"]
                for record in volume
            )

            if assigned_rows > expected_rows:

                raise ContinuousIndexError(
                    "Candles assigned to multiple sessions"
                )

            unassigned = []

            if assigned_rows < expected_rows:

                unassigned = fetch_records(
                    connection,
                    UNASSIGNED_QUERY
                )

            unassigned_rows = sum(
                record["candle_count"]
                for record in unassigned
            )

            if (
                assigned_rows + unassigned_rows
                != expected_rows
            ):

                raise ContinuousIndexError(
                    "Session row accounting mismatch"
                )

            return volume, unassigned

        finally:

            connection.close()

def select_contract(
    previous_volume: list[dict]
) -> dict | None:

    eligible = [
        record
        for record in previous_volume
        if record["total_volume"] > 0
    ]

    if not eligible:
        return None

    return min(
        eligible,

        key=lambda record: (
            -record["total_volume"],
            record["symbol"],
            record["publisher_id"],
            record["instrument_id"]
        )
    )

def construct_session_index(
    sessions: tuple[ExchangeSession, ...],
    volume: list[dict],
    *,
    dataset_start: datetime,
    dataset_end: datetime
) -> list[dict]:

    by_date = defaultdict(list)

    for record in volume:

        by_date[
            record["trading_date"]
        ].append(record)

    result = []

    last_selected = None

    for index, session in enumerate(sessions):

        previous = (
            sessions[index - 1]
            if index > 0
            else None
        )

        complete = session.is_within_dataset(
            dataset_start,
            dataset_end
        )

        previous_complete = (
            previous is not None

            and previous.market_close
            <= session.market_open

            and previous.is_within_dataset(
                dataset_start,
                dataset_end
            )
        )

        prior_volume = (
            by_date[previous.trading_date]

            if previous_complete

            else []
        )

        selected = select_contract(
            prior_volume
        )

        current = None
        identity = None

        if selected is not None:

            identity = contract_identity(
                selected
            )

            matches = [
                record
                for record in by_date[
                    session.trading_date
                ]
                if contract_identity(record) == identity
            ]

            if len(matches) > 1:

                raise ContinuousIndexError(
                    "Duplicate session contract summary"
                )

            if matches:

                current = matches[0]

        rollover = (
            identity is not None
            and last_selected is not None
            and identity != last_selected
        )

        previous_contract = (
            last_selected[2]
            if rollover
            else None
        )

        if identity is not None:

            last_selected = identity

        status = "ready"

        if not complete:

            status = "partial_dataset_session"

        elif session.research_start is None:

            status = "no_full_cash_window"

        elif selected is None:

            status = "no_prior_volume"

        elif current is None:

            status = "selected_contract_missing"

        elif current["fair_price_ticks"] is None:

            status = "missing_fair_price"

        reference_ticks = (
            current["fair_price_ticks"]
            if current is not None
            else None
        )

        research_candles = (
            current["research_candles"]
            if current is not None
            else 0
        )

        coverage_ratio = (
            research_candles / session.research_seconds
            if session.research_seconds > 0
            else None
        )

        result.append({
            "trading_date": session.trading_date,

            "market_open": session.market_open,

            "market_close": session.market_close,

            "segments": session.segments,

            "research_start": session.research_start,

            "research_end": session.research_end,

            "complete_dataset_bounds": complete,

            "scheduled_seconds": session.scheduled_seconds,

            "status": status,

            "symbol": (
                selected["symbol"]
                if selected is not None
                else None
            ),

            "publisher_id": (
                selected["publisher_id"]
                if selected is not None
                else None
            ),

            "instrument_id": (
                selected["instrument_id"]
                if selected is not None
                else None
            ),

            "selection_source_date": (
                previous.trading_date
                if selected is not None
                else None
            ),

            "selection_available_at": (
                previous.market_close
                if selected is not None
                else None
            ),

            "previous_session_volume": (
                selected["total_volume"]
                if selected is not None
                else None
            ),

            "previous_session_candles": (
                selected["candle_count"]
                if selected is not None
                else None
            ),

            "current_session_volume": (
                current["total_volume"]
                if current is not None
                else None
            ),

            "current_session_candles": (
                current["candle_count"]
                if current is not None
                else 0
            ),

            "rollover": rollover,

            "rolled_from": previous_contract,

            "fair_price_ticks": reference_ticks,

            "fair_price_available_at": (
                session.research_start
                + timedelta(seconds=1)

                if reference_ticks is not None
                else None
            ),

            "research_candles": research_candles,

            "research_coverage_ratio": coverage_ratio,

            "first_research_timestamp": (
                current["first_research_timestamp"]
                if current is not None
                else None
            ),

            "last_research_timestamp": (
                current["last_research_timestamp"]
                if current is not None
                else None
            )
        })

    return result

def verify_audited_files(
    root: Path,
    audit: dict
) -> tuple[Path, ...]:

    if audit.get("passed") is not True:

        raise ContinuousIndexError(
            "Dataset must pass its structural audit"
        )

    if (
        audit.get("instrument") != "NQ"
        or audit.get("resolution_seconds") != 1
    ):

        raise ContinuousIndexError(
            "Expected an audited NQ one-second dataset"
        )

    files = discover_parquet_files(root)

    expected = {
        record["path"]: record["sha256"]
        for record in audit["files"]
    }

    actual = {
        path.relative_to(root).as_posix(): (
            file_checksum(path)
        )
        for path in files
    }

    if actual != expected:

        raise ContinuousIndexError(
            "Dataset files differ from the audited manifest"
        )

    fingerprint = dataset_fingerprint([
        {
            "path": path,
            "sha256": checksum
        }

        for path, checksum in actual.items()
    ])

    if fingerprint != audit["dataset_fingerprint"]:

        raise ContinuousIndexError(
            "Dataset fingerprint mismatch"
        )

    return files

def build_continuous_index(
    root: Path,
    audit: dict,
    *,
    threads: int = 4,
    memory_limit: str = "2GB",
    on_progress=None
) -> dict:

    if type(threads) is not int or threads < 1:

        raise ValueError("Invalid thread count")

    root = Path(root).resolve()

    if on_progress is not None:
        on_progress("Verifying audited dataset...")

    files = verify_audited_files(
        root,
        audit
    )

    quality = audit["quality"]

    dataset_start = datetime.fromisoformat(
        quality["first_timestamp"]
    )

    # Convert the last observed second to an
    # exclusive dataset boundary.

    dataset_end = datetime.fromisoformat(
        quality["last_timestamp"]
    ) + timedelta(seconds=1)

    if on_progress is not None:
        on_progress("Building exchange calendar...")

    calendar = build_exchange_sessions(
        dataset_start.date() - timedelta(days=2),

        dataset_end.date() + timedelta(days=2)
    )

    sessions = tuple(
        session
        for session in calendar
        if (
            session.market_open < dataset_end

            and session.market_close > dataset_start
        )
    )

    if not sessions:

        raise ContinuousIndexError(
            "No sessions intersect the dataset"
        )

    if on_progress is not None:
        on_progress("Aggregating contract volume...")

    volume, unassigned = aggregate_session_volume(
        files,
        sessions,
        quality["total_rows"],

        threads=threads,
        memory_limit=memory_limit
    )

    if on_progress is not None:
        on_progress("Selecting continuous contracts...")

    index = construct_session_index(
        sessions,
        volume,

        dataset_start=dataset_start,
        dataset_end=dataset_end
    )

    status_counts = defaultdict(int)

    for record in index:

        status_counts[record["status"]] += 1

    observed_dates = {
        record["trading_date"]
        for record in volume
    }

    missing_sessions = [
        session.trading_date

        for session in sessions

        if session.is_within_dataset(
            dataset_start,
            dataset_end
        )

        and session.trading_date not in observed_dates
    ]

    assigned_rows = sum(
        record["candle_count"]
        for record in volume
    )

    unassigned_rows = sum(
        record["candle_count"]
        for record in unassigned
    )

    rollovers = [
        record

        for record in index

        if record["rollover"]
    ]

    review_required = bool(
        unassigned_rows

        or missing_sessions

        or status_counts.get(
            "selected_contract_missing",
            0
        )

        or status_counts.get(
            "missing_fair_price",
            0
        )

        or any(
            record["status"] == "no_prior_volume"
            and position >= 2

            for position, record in enumerate(index)
        )
    )

    payload = {
        "schema_version": INDEX_SCHEMA_VERSION,

        "dataset_fingerprint": (
            audit["dataset_fingerprint"]
        ),

        "dataset_start": dataset_start,

        "dataset_end_exclusive": dataset_end,

        "rollover_policy": ROLLOVER_POLICY,

        "calendar": {
            "futures": "CME_Equity",

            "cash": "NYSE",

            "version": version(
                "pandas-market-calendars"
            ),

            "override_version": CALENDAR_OVERRIDE_VERSION,

            "override_sources": CALENDAR_SOURCES,

            "timezone": "America/New_York",

            "research_window": "09:30-12:00"
        },

        "calendar_review_required": review_required,

        "total_sessions": len(index),

        "ready_sessions": status_counts.get(
            "ready",
            0
        ),

        "status_counts": dict(status_counts),

        "assigned_candles": assigned_rows,

        "unassigned_candles": unassigned_rows,

        "unassigned_coverage": unassigned,

        "missing_sessions": missing_sessions,

        "rollover_count": len(rollovers),

        "sessions": index,

        "contract_volume": volume
    }

    # Include calendar, rollover policy and session
    # selections in a reproducible index identity.

    canonical = json.dumps(
        payload,

        sort_keys=True,
        separators=(",", ":"),

        default=lambda value: value.isoformat(),

        allow_nan=False
    )

    payload["index_fingerprint"] = sha256(
        canonical.encode("utf-8")
    ).hexdigest()

    return payload

