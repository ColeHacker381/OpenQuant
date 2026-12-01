import json
import pytest

from dataclasses import replace
from datetime import (
    date,
    datetime,
    timedelta,
    timezone
)

import pyarrow as pa
import pyarrow.parquet as pq

from openquant.market import (
    OHLCVBar,
    BarInterval,
    SessionWindow,
    HistoricalDataset,
    HistoricalDatasetError,
    aggregate_candles,
    floor_timestamp,
    partition_dates
)

from openquant.market.exchange_calendar import (
    build_exchange_sessions
)

from openquant.market.continuous import (
    build_continuous_index
)

from openquant.market.quality import (
    audit_dataset,
    save_audit_report
)


# ==================================================
# Fixtures and helpers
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


TIMESTAMP = datetime(
    2025, 1, 7, 14, 30,
    tzinfo=timezone.utc
)


def candle(
    timestamp,
    price=80_000,
    volume=10,
    symbol="NQH5",
    instrument_id=100
):

    return {
        "timestamp": timestamp,
        "publisher_id": 1,
        "instrument_id": instrument_id,
        "symbol": symbol,
        "open_ticks": price,
        "high_ticks": price + 4,
        "low_ticks": price - 4,
        "close_ticks": price + 1,
        "volume": volume
    }


def second_bar(
    offset,
    price=80_000,
    volume=10
):

    row = candle(
        TIMESTAMP + timedelta(seconds=offset),
        price=price,
        volume=volume
    )

    return OHLCVBar(
        timestamp=row["timestamp"],
        symbol=row["symbol"],
        interval=BarInterval.SECOND_1,
        open_ticks=row["open_ticks"],
        high_ticks=row["high_ticks"],
        low_ticks=row["low_ticks"],
        close_ticks=row["close_ticks"],
        volume=row["volume"]
    )


@pytest.fixture
def source():

    return (
        second_bar(0, 80_000, 10),
        second_bar(1, 80_004, 20),
        second_bar(59, 79_996, 30),
        second_bar(60, 80_008, 40)
    )


@pytest.fixture
def segments():

    return (
        (
            TIMESTAMP,
            TIMESTAMP + timedelta(minutes=2)
        ),
    )


@pytest.fixture
def dataset_paths(tmp_path):

    root = tmp_path / "market"
    root.mkdir()

    sessions = build_exchange_sessions(
        date(2025, 1, 6),
        date(2025, 1, 8)
    )

    rows = []

    for session in sessions:

        rows.append(
            candle(session.market_open)
        )

        rows.append(
            candle(
                session.research_start
                - timedelta(seconds=1)
            )
        )

        for offset, price, volume in (
            (0, 80_000, 10),
            (1, 80_004, 20),
            (59, 79_996, 30),
            (60, 80_008, 40)
        ):

            rows.append(
                candle(
                    session.research_start
                    + timedelta(seconds=offset),

                    price=price,
                    volume=volume
                )
            )

        rows.append(
            candle(
                session.market_close
                - timedelta(seconds=1)
            )
        )

        # Another contract is present, but its
        # prior-session volume is lower.

        rows.append(
            candle(
                session.research_start,

                price=90_000,

                volume=1,

                symbol="NQM5",

                instrument_id=101
            )
        )

    pq.write_table(
        pa.Table.from_pylist(
            rows,
            schema=SCHEMA
        ),

        root / "test.parquet"
    )

    audit = audit_dataset(
        root,
        threads=1,
        memory_limit="512MB"
    )

    assert audit["passed"]

    audit_path = tmp_path / "audit.json"

    save_audit_report(
        audit,
        audit_path
    )

    index = build_continuous_index(
        root,

        json.loads(
            audit_path.read_text()
        ),

        threads=1,

        memory_limit="512MB"
    )

    assert not index["calendar_review_required"]

    index_path = tmp_path / "index.json"

    save_audit_report(
        index,
        index_path
    )

    return root, audit_path, index_path


def open_dataset(paths, **options):

    root, audit_path, index_path = paths

    return HistoricalDataset.open(
        root,

        audit_path=audit_path,

        index_path=index_path,

        threads=1,

        **options
    )


@pytest.fixture
def dataset(dataset_paths):

    with open_dataset(dataset_paths) as dataset:

        yield dataset


@pytest.fixture
def session(dataset):

    return dataset.get_session(
        date(2025, 1, 7)
    )


# ==================================================
# Timestamp flooring
# ==================================================

def test_minute_floor():

    result = floor_timestamp(
        TIMESTAMP + timedelta(seconds=59),
        BarInterval.MINUTE_1
    )

    assert result == TIMESTAMP


def test_five_minute_floor():

    result = floor_timestamp(
        TIMESTAMP + timedelta(minutes=4),
        BarInterval.MINUTE_5
    )

    assert result == TIMESTAMP


def test_fifteen_minute_floor():

    result = floor_timestamp(
        TIMESTAMP + timedelta(minutes=14),
        BarInterval.MINUTE_15
    )

    assert result == TIMESTAMP


# ==================================================
# Candle aggregation
# ==================================================

def test_second_series(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.SECOND_1,
        segments=segments
    )

    assert result.bars == source

    assert result.observed_seconds == (1, 1, 1, 1)


def test_minute_count(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    assert len(result) == 2


def test_aggregated_ohlc(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    first = result.bars[0]

    assert first.open_ticks == 80_000

    assert first.high_ticks == 80_008

    assert first.low_ticks == 79_992

    assert first.close_ticks == 79_997

    assert first.volume == 60


def test_aggregated_timestamp(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    assert result.bars[0].timestamp == TIMESTAMP

    assert result.bars[1].timestamp == (
        TIMESTAMP + timedelta(minutes=1)
    )


def test_observed_seconds(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    assert result.observed_seconds == (3, 1)


def test_volume_conservation(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    assert result.total_volume == 100


def test_empty_minute_not_fabricated():

    source = (
        second_bar(0),
        second_bar(120)
    )

    result = aggregate_candles(
        source,

        BarInterval.MINUTE_1,

        segments=(
            (
                TIMESTAMP,
                TIMESTAMP + timedelta(minutes=3)
            ),
        )
    )

    assert len(result) == 2

    assert result.bars[1].timestamp == (
        TIMESTAMP + timedelta(minutes=2)
    )


def test_empty_source(segments):

    result = aggregate_candles(
        (),
        BarInterval.MINUTE_1,
        segments=segments
    )

    assert len(result) == 0

    assert result.total_volume == 0


def test_mixed_contracts_rejected(source, segments):

    changed = (
        source[0],

        replace(
            source[1],
            symbol="NQM5"
        )
    )

    with pytest.raises(
        ValueError,
        match="different contracts"
    ):

        aggregate_candles(
            changed,
            BarInterval.MINUTE_1,
            segments=segments
        )


def test_unordered_source_rejected(source, segments):

    with pytest.raises(
        ValueError,
        match="strictly ordered"
    ):

        aggregate_candles(
            tuple(reversed(source)),

            BarInterval.MINUTE_1,

            segments=segments
        )


def test_duplicate_source_rejected(source, segments):

    with pytest.raises(
        ValueError,
        match="strictly ordered"
    ):

        aggregate_candles(
            (source[0], source[0]),

            BarInterval.MINUTE_1,

            segments=segments
        )


def test_partial_edge_bucket_dropped():

    source = (second_bar(30),)

    result = aggregate_candles(
        source,

        BarInterval.MINUTE_1,

        segments=(
            (
                TIMESTAMP + timedelta(seconds=30),
                TIMESTAMP + timedelta(minutes=1)
            ),
        )
    )

    assert len(result) == 0


def test_aggregation_does_not_cross_break():

    source = (
        second_bar(0),
        second_bar(45)
    )

    result = aggregate_candles(
        source,

        BarInterval.MINUTE_1,

        segments=(
            (
                TIMESTAMP,
                TIMESTAMP + timedelta(seconds=15)
            ),

            (
                TIMESTAMP + timedelta(seconds=45),
                TIMESTAMP + timedelta(minutes=1)
            )
        )
    )

    assert len(result) == 0


# ==================================================
# Look-ahead prevention
# ==================================================

def test_no_incomplete_minute(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    available = result.through(
        TIMESTAMP + timedelta(seconds=59)
    )

    assert len(available) == 0


def test_minute_available_at_close(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    available = result.through(
        TIMESTAMP + timedelta(minutes=1)
    )

    assert len(available) == 1


def test_only_completed_seconds(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.SECOND_1,
        segments=segments
    )

    available = result.through(
        TIMESTAMP + timedelta(seconds=1)
    )

    assert len(available) == 1

    assert available.bars[0] == source[0]


def test_before_first_candle(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    assert len(
        result.through(TIMESTAMP)
    ) == 0


def test_naive_as_of_rejected(source, segments):

    result = aggregate_candles(
        source,
        BarInterval.MINUTE_1,
        segments=segments
    )

    with pytest.raises(ValueError):

        result.through(
            TIMESTAMP.replace(tzinfo=None)
        )


# ==================================================
# Historical dataset retrieval
# ==================================================

def test_ready_dates(dataset):

    assert dataset.ready_dates == (
        date(2025, 1, 7),
        date(2025, 1, 8)
    )


def test_not_ready_session_rejected(dataset):

    with pytest.raises(
        HistoricalDatasetError,
        match="not ready"
    ):

        dataset.get_session(
            date(2025, 1, 6)
        )


def test_unknown_session(dataset):

    with pytest.raises(KeyError):

        dataset.get_session(
            date(2020, 1, 1)
        )


def test_selected_contract(session):

    assert session.symbol == "NQH5"

    assert session.instrument_id == 100


def test_research_second_count(session):

    result = session.history(
        BarInterval.SECOND_1
    )

    assert len(result) == 4


def test_retrieval_filters_other_contract(session):

    result = session.history(
        BarInterval.SECOND_1
    )

    assert all(
        bar.symbol == "NQH5"
        for bar in result
    )

    assert max(
        bar.high_ticks
        for bar in result
    ) < 90_000


def test_historical_minute_retrieval(session):

    result = session.history(
        BarInterval.MINUTE_1
    )

    assert len(result) == 2

    assert result.total_volume == 100


def test_session_as_of_retrieval(session):

    available = session.bars(
        BarInterval.MINUTE_1,

        as_of=(
            session.research_start
            + timedelta(minutes=1)
        )
    )

    assert len(available) == 1


def test_research_volume_conservation(session):

    source = session.history(
        BarInterval.SECOND_1
    )

    for interval in (
        BarInterval.MINUTE_1,
        BarInterval.MINUTE_5,
        BarInterval.MINUTE_15
    ):

        result = session.history(interval)

        assert result.total_volume == (
            source.total_volume
        )


def test_premarket_retrieval(session):

    result = session.history(
        BarInterval.SECOND_1,

        window=SessionWindow.PREMARKET
    )

    assert len(result) == 2

    assert all(
        bar.timestamp < session.research_start
        for bar in result
    )


def test_full_session_retrieval(session):

    result = session.history(
        BarInterval.SECOND_1,

        window=SessionWindow.FULL_SESSION
    )

    assert len(result) == 7


def test_fair_price_not_available_at_open(session):

    assert session.fair_price_at(
        session.research_start
    ) is None


def test_fair_price_available_after_first_second(
    session
):

    assert session.fair_price_at(
        session.research_start
        + timedelta(seconds=1)
    ) == 20_000


def test_session_iteration(dataset):

    dates = tuple(
        session.trading_date

        for session in dataset.iter_sessions()
    )

    assert dates == dataset.ready_dates


def test_session_date_filter(dataset):

    sessions = tuple(
        dataset.iter_sessions(
            start=date(2025, 1, 8)
        )
    )

    assert len(sessions) == 1


# ==================================================
# Coverage diagnostics
# ==================================================

def test_coverage_expected_seconds(session):

    report = session.coverage()

    assert report.expected_seconds == 9000

    assert report.observed_seconds == 4

    assert report.missing_seconds == 8996


def test_coverage_ratio(session):

    report = session.coverage()

    assert report.coverage_ratio == pytest.approx(
        4 / 9000
    )


def test_trailing_gap_detected(session):

    report = session.coverage()

    assert report.longest_gap.missing_seconds == 8939

    assert report.longest_gap.end == (
        session.research_end
    )


def test_gap_count(session):

    report = session.coverage()

    assert report.gap_count == 2


# ==================================================
# Cache and resource management
# ==================================================

def test_cached_series_identity(session):

    first = session.history(
        BarInterval.MINUTE_1
    )

    second = session.history(
        BarInterval.MINUTE_1
    )

    assert first is second


def test_cache_eviction(dataset_paths):

    with open_dataset(
        dataset_paths,
        cache_size=1
    ) as dataset:

        session = dataset.get_session(
            date(2025, 1, 7)
        )

        first = session.history(
            BarInterval.SECOND_1
        )

        session.history(
            BarInterval.MINUTE_1
        )

        second = session.history(
            BarInterval.SECOND_1
        )

        assert first == second

        assert first is not second


def test_closed_dataset_rejected(dataset_paths):

    dataset = open_dataset(dataset_paths)

    session = dataset.get_session(
        date(2025, 1, 7)
    )

    dataset.close()

    with pytest.raises(
        HistoricalDatasetError,
        match="closed"
    ):

        session.history()


def test_close_is_idempotent(dataset_paths):

    dataset = open_dataset(dataset_paths)

    dataset.close()

    dataset.close()


# ==================================================
# Provenance
# ==================================================

def test_dataset_fingerprints(dataset):

    assert len(dataset.dataset_fingerprint) == 64

    assert len(dataset.index_fingerprint) == 64


def test_modified_index_rejected(dataset_paths):

    root, audit_path, index_path = dataset_paths

    data = json.loads(
        index_path.read_text()
    )

    data["ready_sessions"] = 999

    index_path.write_text(
        json.dumps(data)
    )

    with pytest.raises(
        HistoricalDatasetError,
        match="fingerprint"
    ):

        open_dataset(dataset_paths)


# ==================================================
# Chronological partitions
# ==================================================

def test_reference_partition_sizes():

    dates = tuple(
        date(2024, 1, 1)
        + timedelta(days=index)

        for index in range(584)
    )

    result = partition_dates(dates)

    assert len(result.development) == 350

    assert len(result.validation) == 117

    assert len(result.holdout) == 117

    assert result.total_sessions == 584


def test_partition_preserves_order():

    dates = tuple(
        date(2024, 1, 1)
        + timedelta(days=index)

        for index in range(20)
    )

    result = partition_dates(dates)

    assert (
        result.development
        + result.validation
        + result.holdout
    ) == dates


def test_partition_has_no_overlap():

    dates = tuple(
        date(2024, 1, 1)
        + timedelta(days=index)

        for index in range(20)
    )

    result = partition_dates(dates)

    assert not (
        set(result.development)
        & set(result.validation)
    )

    assert not (
        set(result.validation)
        & set(result.holdout)
    )

    assert not (
        set(result.development)
        & set(result.holdout)
    )


def test_partition_rejects_duplicates():

    dates = (date(2025, 1, 1),) * 10

    with pytest.raises(ValueError):

        partition_dates(dates)


def test_partition_rejects_small_dataset():

    with pytest.raises(ValueError):

        partition_dates(())