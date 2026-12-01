import json
import shutil
import pytest

from datetime import (
    datetime,
    timedelta,
    timezone
)

import pyarrow as pa
import pyarrow.parquet as pq

from openquant.market.quality import (
    DatasetQualityError,
    discover_parquet_files,
    validate_parquet_schema,
    inspect_parquet_file,
    file_checksum,
    dataset_fingerprint,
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
    2026, 1, 5, 14, 30,
    tzinfo=timezone.utc
)


def candle(**changes):

    row = {
        "timestamp": TIMESTAMP,

        "publisher_id": 1,

        "instrument_id": 100,

        "symbol": "NQH6",

        "open_ticks": 80_000,

        "high_ticks": 80_020,

        "low_ticks": 79_990,

        "close_ticks": 80_010,

        "volume": 50
    }

    row.update(changes)

    return row


def write_file(root, rows, name="test.parquet"):

    root.mkdir(
        parents=True,
        exist_ok=True
    )

    path = root / name

    table = pa.Table.from_pylist(
        rows,
        schema=SCHEMA
    )

    pq.write_table(table, path)

    return path


def audit(root):

    return audit_dataset(
        root,
        threads=1,
        memory_limit="512MB"
    )


@pytest.fixture
def dataset(tmp_path):

    root = tmp_path / "dataset"

    write_file(
        root,
        [
            candle(),

            candle(
                timestamp=TIMESTAMP
                + timedelta(seconds=1)
            )
        ]
    )

    return root


# ==================================================
# File discovery
# ==================================================

def test_discover_parquet_files(dataset):

    files = discover_parquet_files(dataset)

    assert len(files) == 1

    assert files[0].name == "test.parquet"


def test_empty_directory(tmp_path):

    with pytest.raises(
        DatasetQualityError,
        match="No Parquet"
    ):

        discover_parquet_files(tmp_path)


def test_missing_directory(tmp_path):

    with pytest.raises(DatasetQualityError):

        discover_parquet_files(
            tmp_path / "missing"
        )


def test_recursive_discovery(dataset):

    write_file(
        dataset / "nested",
        [candle()]
    )

    assert len(
        discover_parquet_files(dataset)
    ) == 2


# ==================================================
# Schema validation
# ==================================================

def test_valid_schema():

    validate_parquet_schema(SCHEMA)


def test_missing_column():

    schema = SCHEMA.remove(
        SCHEMA.get_field_index("volume")
    )

    with pytest.raises(
        DatasetQualityError,
        match="Missing required columns"
    ):

        validate_parquet_schema(schema)


def test_naive_timestamp_schema():

    schema = SCHEMA.set(
        0,
        pa.field(
            "timestamp",
            pa.timestamp("ns")
        )
    )

    with pytest.raises(
        DatasetQualityError,
        match="timezone"
    ):

        validate_parquet_schema(schema)


def test_incorrect_price_type():

    schema = SCHEMA.set(
        SCHEMA.get_field_index("open_ticks"),

        pa.field(
            "open_ticks",
            pa.float64()
        )
    )

    with pytest.raises(DatasetQualityError):

        validate_parquet_schema(schema)


def test_large_string_symbol_schema():

    schema = SCHEMA.set(
        SCHEMA.get_field_index("symbol"),

        pa.field(
            "symbol",
            pa.large_string()
        )
    )

    validate_parquet_schema(schema)


# ==================================================
# File inspection and fingerprints
# ==================================================

def test_file_inspection(dataset):

    path = dataset / "test.parquet"

    report = inspect_parquet_file(
        path,
        dataset
    )

    assert report["rows"] == 2

    assert report["path"] == "test.parquet"

    assert report["row_groups"] > 0

    assert report["misaligned_timestamps"] == 0

    assert len(report["sha256"]) == 64


def test_checksum_reproducibility(dataset):

    path = dataset / "test.parquet"

    assert file_checksum(path) == (
        file_checksum(path)
    )


def test_fingerprint_file_order():

    reports = [
        {
            "path": "a.parquet",
            "sha256": "a" * 64
        },

        {
            "path": "b.parquet",
            "sha256": "b" * 64
        }
    ]

    assert dataset_fingerprint(reports) == (
        dataset_fingerprint(
            list(reversed(reports))
        )
    )


def test_dataset_relocation(dataset, tmp_path):

    first = audit(dataset)

    destination = tmp_path / "relocated"

    shutil.copytree(
        dataset,
        destination
    )

    second = audit(destination)

    assert first["dataset_fingerprint"] == (
        second["dataset_fingerprint"]
    )


def test_modified_data_changes_fingerprint(dataset):

    first = audit(dataset)

    write_file(
        dataset,

        [
            candle(volume=100),

            candle(
                timestamp=TIMESTAMP
                + timedelta(seconds=1)
            )
        ]
    )

    second = audit(dataset)

    assert first["dataset_fingerprint"] != (
        second["dataset_fingerprint"]
    )


# ==================================================
# Valid dataset
# ==================================================

def test_valid_dataset(dataset):

    report = audit(dataset)

    assert report["passed"]

    assert report["issues"] == []

    assert report["quality"]["total_rows"] == 2

    assert report["metadata_rows"] == 2


def test_dataset_price_bounds(dataset):

    report = audit(dataset)

    quality = report["quality"]

    assert quality["minimum_price_ticks"] == 79_990

    assert quality["maximum_price_ticks"] == 80_020


def test_dataset_volume(dataset):

    report = audit(dataset)

    assert report["quality"]["total_volume"] == 100


def test_multiple_contracts_same_timestamp(tmp_path):

    write_file(
        tmp_path,
        [
            candle(),

            candle(
                symbol="NQM6",
                instrument_id=101
            )
        ]
    )

    report = audit(tmp_path)

    assert report["passed"]

    assert report["quality"]["unique_symbols"] == 2

    assert report["duplicates"]["duplicate_groups"] == 0


# ==================================================
# Data corruption
# ==================================================

@pytest.mark.parametrize(
    "changes,metric",
    [
        (
            {"high_ticks": 79_000},

            "invalid_ohlc_rows"
        ),

        (
            {"close_ticks": 81_000},

            "invalid_ohlc_rows"
        ),

        (
            {"low_ticks": -1},

            "invalid_price_rows"
        ),

        (
            {"volume": -1},

            "negative_volume_rows"
        ),

        (
            {"instrument_id": 0},

            "invalid_identifier_rows"
        ),

        (
            {"symbol": "NQH6-NQM6"},

            "invalid_symbol_rows"
        ),

        (
            {"open_ticks": None},

            "null_rows"
        )
    ]
)
def test_invalid_candle(
    tmp_path,
    changes,
    metric
):

    write_file(
        tmp_path,
        [candle(**changes)]
    )

    report = audit(tmp_path)

    assert not report["passed"]

    assert report["quality"][metric] == 1


def test_zero_volume_warning(tmp_path):

    write_file(
        tmp_path,
        [candle(volume=0)]
    )

    report = audit(tmp_path)

    assert report["passed"]

    assert report["quality"]["zero_volume_rows"] == 1

    assert report["warnings"]


def test_empty_dataset(tmp_path):

    write_file(
        tmp_path,
        []
    )

    report = audit(tmp_path)

    assert not report["passed"]

    assert report["quality"]["total_rows"] == 0


# ==================================================
# Timestamp validation
# ==================================================

def test_misaligned_timestamp(tmp_path):

    write_file(
        tmp_path,

        [
            candle(
                timestamp=TIMESTAMP
                + timedelta(milliseconds=500)
            )
        ]
    )

    report = audit(tmp_path)

    assert not report["passed"]

    assert report["misaligned_timestamps"] == 1


def test_nanosecond_misalignment(tmp_path):

    path = write_file(
        tmp_path,
        [candle()]
    )

    table = pq.read_table(path)

    timestamp_ns = (
        table["timestamp"]
        .cast(pa.int64())[0]
        .as_py()
    )

    table = table.set_column(
        0,

        SCHEMA.field("timestamp"),

        pa.array(
            [timestamp_ns + 1],

            type=SCHEMA.field("timestamp").type
        )
    )

    pq.write_table(table, path)

    report = audit(tmp_path)

    assert not report["passed"]

    assert report["misaligned_timestamps"] == 1


def test_sparse_candles_are_valid(tmp_path):

    write_file(
        tmp_path,

        [
            candle(),

            candle(
                timestamp=TIMESTAMP
                + timedelta(seconds=30)
            )
        ]
    )

    report = audit(tmp_path)

    # Missing intervals do not automatically
    # indicate corrupt market data.

    assert report["passed"]


# ==================================================
# Duplicate detection
# ==================================================

def test_exact_duplicate(tmp_path):

    write_file(
        tmp_path,
        [candle(), candle()]
    )

    report = audit(tmp_path)

    assert not report["passed"]

    assert report["duplicates"]["duplicate_groups"] == 1

    assert report["duplicates"]["excess_duplicate_rows"] == 1

    assert report["duplicates"]["conflicting_groups"] == 0


def test_multiple_duplicates(tmp_path):

    write_file(
        tmp_path,
        [candle(), candle(), candle()]
    )

    report = audit(tmp_path)

    assert report["duplicates"]["duplicate_groups"] == 1

    assert report["duplicates"]["excess_duplicate_rows"] == 2


def test_conflicting_duplicate(tmp_path):

    write_file(
        tmp_path,
        [
            candle(),

            candle(volume=100)
        ]
    )

    report = audit(tmp_path)

    assert not report["passed"]

    assert report["duplicates"]["conflicting_groups"] == 1


def test_conflicting_symbol(tmp_path):

    write_file(
        tmp_path,

        [
            candle(),

            candle(symbol="NQM6")
        ]
    )

    report = audit(tmp_path)

    assert not report["passed"]

    assert report["duplicates"]["conflicting_groups"] == 1


def test_cross_file_duplicate(tmp_path):

    write_file(
        tmp_path,
        [candle()],
        name="first.parquet"
    )

    write_file(
        tmp_path,
        [candle()],
        name="second.parquet"
    )

    report = audit(tmp_path)

    assert not report["passed"]

    assert report["duplicates"]["excess_duplicate_rows"] == 1


def test_same_instrument_different_second(dataset):

    report = audit(dataset)

    assert report["duplicates"]["duplicate_groups"] == 0


# ==================================================
# Coverage reporting
# ==================================================

def test_daily_coverage(dataset):

    report = audit(dataset)

    coverage = report["daily_coverage"]

    assert len(coverage) == 1

    assert coverage[0]["symbol"] == "NQH6"

    assert coverage[0]["candle_count"] == 2

    assert coverage[0]["total_volume"] == 100


def test_multiple_observed_dates(tmp_path):

    write_file(
        tmp_path,
        [
            candle(),

            candle(
                timestamp=TIMESTAMP
                + timedelta(days=1)
            )
        ]
    )

    report = audit(tmp_path)

    assert report["observed_utc_dates"] == 2

    assert len(report["daily_coverage"]) == 2


# ==================================================
# Audit report persistence
# ==================================================

def test_save_report(dataset, tmp_path):

    report = audit(dataset)

    destination = (
        tmp_path / "metadata" / "audit.json"
    )

    save_audit_report(
        report,
        destination
    )

    restored = json.loads(
        destination.read_text()
    )

    assert restored["passed"]

    assert restored["dataset_fingerprint"] == (
        report["dataset_fingerprint"]
    )

    assert restored["quality"]["total_rows"] == 2


def test_failed_audit_can_be_saved(tmp_path):

    root = tmp_path / "dataset"

    write_file(
        root,
        [candle(), candle()]
    )

    report = audit(root)

    destination = tmp_path / "failed_audit.json"

    save_audit_report(
        report,
        destination
    )

    restored = json.loads(
        destination.read_text()
    )

    assert not restored["passed"]


def test_audit_report_replacement(
    dataset,
    tmp_path
):

    destination = tmp_path / "audit.json"

    first = audit(dataset)

    save_audit_report(
        first,
        destination
    )

    second = audit(dataset)

    save_audit_report(
        second,
        destination
    )

    restored = json.loads(
        destination.read_text()
    )

    assert restored["created_at"] == (
        second["created_at"]
    )


def test_progress_callback(dataset):

    updates = []

    audit_dataset(
        dataset,

        threads=1,

        memory_limit="512MB",

        on_progress=updates.append
    )

    assert updates