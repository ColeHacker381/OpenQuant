import json
import pytest

from datetime import (
    date,
    datetime,
    timedelta,
    timezone
)

import pyarrow as pa
import pyarrow.parquet as pq

from openquant.market.exchange_calendar import (
    build_exchange_sessions,
    subtract_break
)

from openquant.market.continuous import (
    ContinuousIndexError,
    select_contract,
    construct_session_index,
    aggregate_session_volume,
    build_continuous_index,
    verify_audited_files
)

from openquant.market.quality import (
    audit_dataset,
    save_audit_report
)


# ==================================================
# Fixtures and helpers
# ==================================================

@pytest.fixture
def sessions():

    return build_exchange_sessions(
        date(2025, 1, 6),
        date(2025, 1, 8)
    )


def volume_record(
    session,
    *,
    symbol="NQH5",
    instrument_id=100,
    volume=1000,
    fair_price=80_000
):

    return {
        "trading_date": session.trading_date,
        "symbol": symbol,
        "publisher_id": 1,
        "instrument_id": instrument_id,
        "total_volume": volume,
        "candle_count": 100,
        "first_timestamp": session.market_open,

        "last_timestamp": (
            session.market_close
            - timedelta(seconds=1)
        ),

        "research_candles": 50,

        "first_research_timestamp": (
            session.research_start
        ),

        "last_research_timestamp": (
            session.research_end
            - timedelta(seconds=1)
            if session.research_end is not None
            else None
        ),

        "fair_price_ticks": fair_price
    }


def construct(sessions, volume, **changes):

    arguments = {
        "dataset_start": sessions[0].market_open,
        "dataset_end": sessions[-1].market_close
    }

    arguments.update(changes)

    return construct_session_index(
        sessions,
        volume,
        **arguments
    )


# ==================================================
# Exchange calendar
# ==================================================

def test_regular_winter_session():

    session = build_exchange_sessions(
        date(2025, 1, 6),
        date(2025, 1, 6)
    )[0]

    assert session.market_open == datetime(
        2025, 1, 5, 23, 0,
        tzinfo=timezone.utc
    )

    assert session.market_close == datetime(
        2025, 1, 6, 22, 0,
        tzinfo=timezone.utc
    )

    assert session.scheduled_seconds == 23 * 3600


def test_regular_summer_session():

    session = build_exchange_sessions(
        date(2025, 7, 7),
        date(2025, 7, 7)
    )[0]

    assert session.market_open.hour == 22

    assert session.market_close.hour == 21

    assert session.research_start.hour == 13

    assert session.research_start.minute == 30


def test_no_legacy_afternoon_break(sessions):

    assert len(sessions[0].segments) == 1


def test_research_window_duration(sessions):

    assert sessions[0].research_seconds == 9000


def test_sunday_evening_belongs_to_monday(sessions):

    session = sessions[0]

    assert session.trading_date.weekday() == 0

    assert session.market_open.weekday() == 6

    assert session.contains(
        session.market_open
    )


def test_market_close_exclusive(sessions):

    session = sessions[0]

    assert not session.contains(
        session.market_close
    )


def test_market_maintenance_excluded(sessions):

    session = sessions[0]

    assert not session.contains(
        session.market_close
        + timedelta(minutes=30)
    )


def test_spring_dst_transition():

    sessions = build_exchange_sessions(
        date(2025, 3, 7),
        date(2025, 3, 10)
    )

    assert sessions[0].research_start.hour == 14

    assert sessions[1].research_start.hour == 13


def test_fall_dst_transition():

    sessions = build_exchange_sessions(
        date(2025, 10, 31),
        date(2025, 11, 3)
    )

    assert sessions[0].research_start.hour == 13

    assert sessions[1].research_start.hour == 14


def test_thanksgiving_no_research_window():

    sessions = build_exchange_sessions(
        date(2025, 11, 27),
        date(2025, 11, 27)
    )

    assert sessions

    assert sessions[0].research_start is None

    assert sessions[0].research_end is None


def test_christmas_closed():

    sessions = build_exchange_sessions(
        date(2025, 12, 25),
        date(2025, 12, 25)
    )

    assert sessions == ()


def test_subtract_break(sessions):

    start = sessions[0].market_open
    end = sessions[0].market_close

    break_start = start + timedelta(hours=2)
    break_end = break_start + timedelta(minutes=15)

    segments = subtract_break(
        ((start, end),),
        break_start,
        break_end
    )

    assert segments == (
        (start, break_start),
        (break_end, end)
    )


def test_zero_length_break(sessions):

    segments = sessions[0].segments

    start = sessions[0].market_open

    assert subtract_break(
        segments,
        start,
        start
    ) == segments


# ==================================================
# Contract selection
# ==================================================

def test_select_highest_volume(sessions):

    records = [
        volume_record(
            sessions[0],
            volume=100
        ),

        volume_record(
            sessions[0],
            symbol="NQM5",
            instrument_id=101,
            volume=200
        )
    ]

    assert select_contract(records)["symbol"] == "NQM5"


def test_empty_volume():

    assert select_contract([]) is None


def test_zero_volume_not_selected(sessions):

    record = volume_record(
        sessions[0],
        volume=0
    )

    assert select_contract([record]) is None


def test_volume_tie_deterministic(sessions):

    records = [
        volume_record(
            sessions[0],
            symbol="NQM5",
            instrument_id=101,
            volume=100
        ),

        volume_record(
            sessions[0],
            symbol="NQH5",
            instrument_id=100,
            volume=100
        )
    ]

    assert select_contract(records) == (
        select_contract(list(reversed(records)))
    )


# ==================================================
# Look-ahead prevention
# ==================================================

def test_first_session_has_no_previous_volume(sessions):

    records = [
        volume_record(sessions[0])
    ]

    index = construct(sessions, records)

    assert index[0]["status"] == "no_prior_volume"

    assert index[0]["symbol"] is None


def test_current_volume_cannot_change_selection(sessions):

    first, second, third = sessions

    records = [
        volume_record(
            first,
            symbol="NQH5",
            instrument_id=100,
            volume=1000
        ),

        volume_record(
            first,
            symbol="NQM5",
            instrument_id=101,
            volume=500
        ),

        volume_record(
            second,
            symbol="NQH5",
            instrument_id=100,
            volume=100
        ),

        volume_record(
            second,
            symbol="NQM5",
            instrument_id=101,
            volume=100_000
        )
    ]

    index = construct(sessions, records)

    # First session favors NQH5.
    # Second session strongly favors NQM5.
    # The switch may only occur in session three.

    assert index[1]["symbol"] == "NQH5"

    assert index[2]["symbol"] == "NQM5"

    assert index[2]["rollover"]

    assert index[2]["rolled_from"] == "NQH5"


def test_selection_source_date(sessions):

    records = [
        volume_record(session)
        for session in sessions
    ]

    index = construct(sessions, records)

    assert index[1]["selection_source_date"] == (
        sessions[0].trading_date
    )

    assert index[1]["selection_available_at"] <= (
        sessions[1].market_open
    )


def test_no_fallback_to_current_contract(sessions):

    records = [
        volume_record(
            sessions[0],
            symbol="NQH5",
            instrument_id=100
        ),

        volume_record(
            sessions[1],
            symbol="NQM5",
            instrument_id=101
        )
    ]

    index = construct(sessions, records)

    assert index[1]["symbol"] == "NQH5"

    assert index[1]["status"] == (
        "selected_contract_missing"
    )


def test_missing_previous_session(sessions):

    records = [
        volume_record(sessions[0]),
        volume_record(sessions[2])
    ]

    index = construct(sessions, records)

    # Do not silently skip over session two
    # and reuse session one's volume.

    assert index[2]["status"] == "no_prior_volume"


def test_partial_first_session_not_used(sessions):

    records = [
        volume_record(session)
        for session in sessions
    ]

    index = construct(
        sessions,
        records,

        dataset_start=(
            sessions[0].market_open
            + timedelta(hours=1)
        )
    )

    assert index[0]["status"] == (
        "partial_dataset_session"
    )

    assert index[1]["status"] == "no_prior_volume"


def test_partial_final_session(sessions):

    records = [
        volume_record(session)
        for session in sessions
    ]

    index = construct(
        sessions,
        records,

        dataset_end=(
            sessions[-1].market_close
            - timedelta(hours=2)
        )
    )

    assert index[-1]["status"] == (
        "partial_dataset_session"
    )


# ==================================================
# Fair price references
# ==================================================

def test_fair_price(sessions):

    records = [
        volume_record(session)
        for session in sessions
    ]

    index = construct(sessions, records)

    assert index[1]["status"] == "ready"

    assert index[1]["fair_price_ticks"] == 80_000


def test_fair_price_availability(sessions):

    records = [
        volume_record(session)
        for session in sessions
    ]

    index = construct(sessions, records)

    assert index[1]["fair_price_available_at"] == (
        sessions[1].research_start
        + timedelta(seconds=1)
    )


def test_missing_fair_price(sessions):

    records = [
        volume_record(sessions[0]),

        volume_record(
            sessions[1],
            fair_price=None
        )
    ]

    index = construct(sessions, records)

    assert index[1]["status"] == "missing_fair_price"

    assert index[1]["fair_price_available_at"] is None


def test_research_coverage_ratio(sessions):

    records = [
        volume_record(session)
        for session in sessions
    ]

    index = construct(sessions, records)

    assert index[1]["research_coverage_ratio"] == (
        pytest.approx(50 / 9000)
    )


# ==================================================
# Synthetic Parquet integration fixtures
# ==================================================

SCHEMA = pa.schema([
    ("timestamp", pa.timestamp("ns", tz="UTC")),
    ("publisher_id", pa.int64()),
    ("instrument_id", pa.int64()),
    ("symbol", pa.string()),
    ("open_ticks", pa.int64()),
    ("high_ticks", pa.int64()),
    ("low_ticks", pa.int64()),
    ("close_ticks", pa.int64()),
    ("volume", pa.int64())
])


def candle(
    timestamp,
    *,
    symbol="NQH5",
    instrument_id=100,
    volume=10,
    price=80_000
):

    return {
        "timestamp": timestamp,
        "publisher_id": 1,
        "instrument_id": instrument_id,
        "symbol": symbol,
        "open_ticks": price,
        "high_ticks": price + 4,
        "low_ticks": price - 4,
        "close_ticks": price,
        "volume": volume
    }


def write_parquet(path, rows):

    pq.write_table(
        pa.Table.from_pylist(
            rows,
            schema=SCHEMA
        ),
        path
    )

    return path


@pytest.fixture
def dataset(tmp_path, sessions):

    root = tmp_path / "market"

    root.mkdir()

    rows = []

    for session in sessions:

        rows.extend([
            candle(session.market_open),

            candle(
                session.research_start,
                price=81_000
            ),

            candle(
                session.market_close
                - timedelta(seconds=1)
            )
        ])

    write_parquet(
        root / "data.parquet",
        rows
    )

    return root


@pytest.fixture
def audit(dataset, tmp_path):

    report = audit_dataset(
        dataset,
        threads=1,
        memory_limit="512MB"
    )

    path = tmp_path / "audit.json"

    save_audit_report(report, path)

    return json.loads(
        path.read_text()
    )


# ==================================================
# SQL session aggregation
# ==================================================

def test_session_aggregation(dataset, sessions):

    volume, unassigned = aggregate_session_volume(
        tuple(dataset.glob("*.parquet")),
        sessions,
        expected_rows=9,
        threads=1,
        memory_limit="512MB"
    )

    assert len(volume) == 3

    assert unassigned == []

    assert sum(
        item["candle_count"]
        for item in volume
    ) == 9

    assert all(
        item["total_volume"] == 30
        for item in volume
    )


def test_sql_fair_price(dataset, sessions):

    volume, _ = aggregate_session_volume(
        tuple(dataset.glob("*.parquet")),
        sessions,
        expected_rows=9,
        threads=1,
        memory_limit="512MB"
    )

    assert volume[0]["fair_price_ticks"] == 81_000

    assert volume[0]["research_candles"] == 1


def test_outside_session_candle(
    tmp_path,
    sessions
):

    path = write_parquet(
        tmp_path / "test.parquet",

        [
            candle(sessions[0].market_open),

            candle(
                sessions[0].market_close
                + timedelta(minutes=15)
            )
        ]
    )

    volume, unassigned = aggregate_session_volume(
        (path,),
        sessions,
        expected_rows=2,
        threads=1,
        memory_limit="512MB"
    )

    assert sum(
        record["candle_count"]
        for record in volume
    ) == 1

    assert sum(
        record["candle_count"]
        for record in unassigned
    ) == 1


def test_row_accounting_mismatch(dataset, sessions):

    with pytest.raises(ContinuousIndexError):

        aggregate_session_volume(
            tuple(dataset.glob("*.parquet")),
            sessions,
            expected_rows=100,
            threads=1,
            memory_limit="512MB"
        )


# ==================================================
# Dataset provenance
# ==================================================

def test_audited_files_verified(dataset, audit):

    files = verify_audited_files(
        dataset,
        audit
    )

    assert len(files) == 1


def test_failed_audit_rejected(dataset, audit):

    audit["passed"] = False

    with pytest.raises(
        ContinuousIndexError,
        match="structural audit"
    ):

        verify_audited_files(
            dataset,
            audit
        )


def test_changed_dataset_rejected(
    dataset,
    audit,
    sessions
):

    write_parquet(
        dataset / "data.parquet",

        [
            candle(
                sessions[0].market_open,
                volume=999
            )
        ]
    )

    with pytest.raises(
        ContinuousIndexError,
        match="audited manifest"
    ):

        verify_audited_files(
            dataset,
            audit
        )


# ==================================================
# Complete index integration
# ==================================================

def test_complete_index(dataset, audit):

    index = build_continuous_index(
        dataset,
        audit,
        threads=1,
        memory_limit="512MB"
    )

    assert index["total_sessions"] == 3

    assert index["ready_sessions"] == 2

    assert index["assigned_candles"] == 9

    assert index["unassigned_candles"] == 0

    assert not index["calendar_review_required"]

    assert index["dataset_fingerprint"] == (
        audit["dataset_fingerprint"]
    )


def test_index_fingerprint_reproducible(
    dataset,
    audit
):

    first = build_continuous_index(
        dataset,
        audit,
        threads=1,
        memory_limit="512MB"
    )

    second = build_continuous_index(
        dataset,
        audit,
        threads=2,
        memory_limit="512MB"
    )

    assert first["index_fingerprint"] == (
        second["index_fingerprint"]
    )


def test_index_persistence(
    dataset,
    audit,
    tmp_path
):

    index = build_continuous_index(
        dataset,
        audit,
        threads=1,
        memory_limit="512MB"
    )

    destination = tmp_path / "index.json"

    save_audit_report(
        index,
        destination
    )

    restored = json.loads(
        destination.read_text()
    )

    assert restored["index_fingerprint"] == (
        index["index_fingerprint"]
    )

    assert restored["ready_sessions"] == 2