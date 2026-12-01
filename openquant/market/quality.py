from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

import json

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


AUDIT_SCHEMA_VERSION = 1

INTEGER_COLUMNS = (
    "publisher_id",
    "instrument_id",
    "open_ticks",
    "high_ticks",
    "low_ticks",
    "close_ticks",
    "volume"
)

REQUIRED_COLUMNS = (
    "timestamp",
    "symbol",
    *INTEGER_COLUMNS
)


class DatasetQualityError(ValueError):
    pass


def file_checksum(
    path: Path,
    chunk_size: int = 8 * 1024 * 1024
) -> str:

    digest = sha256()

    with path.open("rb") as file:

        while chunk := file.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def discover_parquet_files(
    root: Path
) -> tuple[Path, ...]:

    root = Path(root)

    if not root.is_dir():
        raise DatasetQualityError(
            f"Dataset directory does not exist: {root}"
        )

    files = tuple(
        sorted(root.rglob("*.parquet"))
    )

    if not files:
        raise DatasetQualityError(
            f"No Parquet files found: {root}"
        )

    return files


def validate_parquet_schema(schema: pa.Schema):

    if len(schema.names) != len(set(schema.names)):
        raise DatasetQualityError(
            "Duplicate schema column names"
        )

    missing = set(REQUIRED_COLUMNS) - set(schema.names)

    if missing:
        raise DatasetQualityError(
            f"Missing required columns: {sorted(missing)}"
        )

    timestamp_type = schema.field("timestamp").type

    if not pa.types.is_timestamp(timestamp_type):
        raise DatasetQualityError(
            "Timestamp must use an Arrow timestamp type"
        )

    if timestamp_type.tz != "UTC":
        raise DatasetQualityError(
            "Timestamp timezone must be UTC"
        )

    symbol_type = schema.field("symbol").type

    if not (
        pa.types.is_string(symbol_type)
        or pa.types.is_large_string(symbol_type)
    ):
        raise DatasetQualityError(
            "Symbol must be a string"
        )

    for column in INTEGER_COLUMNS:

        column_type = schema.field(column).type

        if not pa.types.is_int64(column_type):
            raise DatasetQualityError(
                f"{column} must be int64"
            )

def inspect_parquet_file(
    path: Path,
    root: Path
) -> dict:

    parquet = pq.ParquetFile(path)

    schema = parquet.schema_arrow

    validate_parquet_schema(schema)

    timestamp_type = schema.field("timestamp").type

    units_per_second = {
        "s": 1,
        "ms": 1000,
        "us": 1_000_000,
        "ns": 1_000_000_000
    }[timestamp_type.unit]

    misaligned = 0

    # Validate original timestamp precision before
    # DuckDB performs any timestamp conversions.

    for batch in parquet.iter_batches(
        batch_size=250_000,
        columns=["timestamp"]
    ):

        timestamps = (
            batch.column(0)
            .drop_null()
            .cast(pa.int64())
            .to_numpy(zero_copy_only=False)
        )

        misaligned += int(
            (
                timestamps % units_per_second != 0
            ).sum()
        )

    return {
        "path": path.relative_to(root).as_posix(),

        "size_bytes": path.stat().st_size,

        "rows": parquet.metadata.num_rows,

        "row_groups": parquet.metadata.num_row_groups,

        "timestamp_unit": timestamp_type.unit,

        "misaligned_timestamps": misaligned,

        "sha256": file_checksum(path)
    }


def dataset_fingerprint(
    file_reports: list[dict]
) -> str:

    manifest = [
        {
            "path": report["path"],

            "sha256": report["sha256"]
        }

        for report in sorted(
            file_reports,
            key=lambda item: item["path"]
        )
    ]

    content = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":")
    )

    return sha256(
        content.encode("utf-8")
    ).hexdigest()

QUALITY_QUERY = """
SELECT
    COUNT(*) AS total_rows,

    COUNT(*) FILTER (
        WHERE
            "timestamp" IS NULL
            OR symbol IS NULL
            OR publisher_id IS NULL
            OR instrument_id IS NULL
            OR open_ticks IS NULL
            OR high_ticks IS NULL
            OR low_ticks IS NULL
            OR close_ticks IS NULL
            OR volume IS NULL
    ) AS null_rows,

    COUNT(*) FILTER (
        WHERE
            high_ticks < low_ticks
            OR open_ticks < low_ticks
            OR open_ticks > high_ticks
            OR close_ticks < low_ticks
            OR close_ticks > high_ticks
    ) AS invalid_ohlc_rows,

    COUNT(*) FILTER (
        WHERE
            open_ticks <= 0
            OR high_ticks <= 0
            OR low_ticks <= 0
            OR close_ticks <= 0
    ) AS invalid_price_rows,

    COUNT(*) FILTER (
        WHERE volume < 0
    ) AS negative_volume_rows,

    COUNT(*) FILTER (
        WHERE volume = 0
    ) AS zero_volume_rows,

    COUNT(*) FILTER (
        WHERE publisher_id <= 0
            OR instrument_id <= 0
    ) AS invalid_identifier_rows,

    COUNT(*) FILTER (
        WHERE NOT regexp_full_match(
            symbol,
            'NQ[HMUZ][0-9]{1,2}'
        )
    ) AS invalid_symbol_rows,

    MIN("timestamp") AS first_timestamp,

    MAX("timestamp") AS last_timestamp,

    COUNT(DISTINCT symbol) AS unique_symbols,

    MIN(low_ticks) AS minimum_price_ticks,

    MAX(high_ticks) AS maximum_price_ticks,

    SUM(volume) AS total_volume

FROM bars
"""

DUPLICATE_QUERY = """
WITH duplicates AS (

    SELECT
        "timestamp",
        publisher_id,
        instrument_id,

        COUNT(*) AS occurrences,

        (
            MIN(symbol) <> MAX(symbol)
            OR MIN(open_ticks) <> MAX(open_ticks)
            OR MIN(high_ticks) <> MAX(high_ticks)
            OR MIN(low_ticks) <> MAX(low_ticks)
            OR MIN(close_ticks) <> MAX(close_ticks)
            OR MIN(volume) <> MAX(volume)
        ) AS conflicting

    FROM bars

    GROUP BY
        "timestamp",
        publisher_id,
        instrument_id

    HAVING COUNT(*) > 1

)

SELECT
    COUNT(*) AS duplicate_groups,

    COALESCE(
        SUM(occurrences - 1),
        0
    ) AS excess_duplicate_rows,

    COUNT(*) FILTER (
        WHERE conflicting
    ) AS conflicting_groups

FROM duplicates
"""

DAILY_COVERAGE_QUERY = """
SELECT
    CAST("timestamp" AS DATE) AS utc_date,

    symbol,

    publisher_id,

    instrument_id,

    COUNT(*) AS candle_count,

    SUM(volume) AS total_volume,

    MIN("timestamp") AS first_timestamp,

    MAX("timestamp") AS last_timestamp

FROM bars

GROUP BY
    utc_date,
    symbol,
    publisher_id,
    instrument_id

ORDER BY
    utc_date,
    symbol,
    publisher_id,
    instrument_id
"""

def query_records(
    connection,
    query: str
) -> list[dict]:

    cursor = connection.execute(query)

    columns = [
        description[0]
        for description in cursor.description
    ]

    return [
        dict(zip(columns, row))
        for row in cursor.fetchall()
    ]


def audit_dataset(
    root: Path,
    *,
    memory_limit: str = "2GB",
    threads: int = 4,
    on_progress=None
) -> dict:

    root = Path(root).resolve()

    if type(threads) is not int or threads < 1:
        raise ValueError("Invalid thread count")

    files = discover_parquet_files(root)

    file_reports = []

    for index, path in enumerate(files, start=1):

        if on_progress is not None:
            on_progress(
                f"Inspecting file {index}/{len(files)}: "
                f"{path.name}"
            )

        file_reports.append(
            inspect_parquet_file(path, root)
        )

    # Temporary disk storage allows DuckDB to spill
    # intermediate data when necessary.

    with TemporaryDirectory(
        prefix="openquant-audit-"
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

            if on_progress is not None:
                on_progress(
                    "Validating candle records..."
                )

            quality = query_records(
                connection,
                QUALITY_QUERY
            )[0]

            if on_progress is not None:
                on_progress(
                    "Checking cross-file duplicates..."
                )

            duplicates = query_records(
                connection,
                DUPLICATE_QUERY
            )[0]

            if on_progress is not None:
                on_progress(
                    "Calculating daily contract coverage..."
                )

            coverage = query_records(
                connection,
                DAILY_COVERAGE_QUERY
            )

        finally:
            connection.close()

    issues = []

    warnings = []

    metadata_rows = sum(
        report["rows"]
        for report in file_reports
    )

    misaligned_timestamps = sum(
        report["misaligned_timestamps"]
        for report in file_reports
    )

    if quality["total_rows"] == 0:
        issues.append("Dataset contains no candles")

    if metadata_rows != quality["total_rows"]:

        issues.append(
            "Parquet metadata row count differs "
            "from scanned row count"
        )

    for metric in (
        "null_rows",
        "invalid_ohlc_rows",
        "invalid_price_rows",
        "negative_volume_rows",
        "invalid_identifier_rows",
        "invalid_symbol_rows"
    ):

        if quality[metric] > 0:

            issues.append(
                f"{metric}: {quality[metric]:,}"
            )

    if misaligned_timestamps > 0:

        issues.append(
            f"Misaligned timestamps: "
            f"{misaligned_timestamps:,}"
        )

    if duplicates["excess_duplicate_rows"] > 0:

        issues.append(
            "Duplicate candle rows: "
            f"{duplicates['excess_duplicate_rows']:,}"
        )

    if duplicates["conflicting_groups"] > 0:

        issues.append(
            "Conflicting candle groups: "
            f"{duplicates['conflicting_groups']:,}"
        )

    if quality["zero_volume_rows"] > 0:

        warnings.append(
            f"Zero-volume candles: "
            f"{quality['zero_volume_rows']:,}"
        )

    observed_dates = sorted({
        row["utc_date"]
        for row in coverage
        if row["utc_date"] is not None
    })

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "instrument": "NQ",

        "resolution_seconds": 1,

        "dataset_root": str(root),

        "dataset_fingerprint": dataset_fingerprint(
            file_reports
        ),

        "execution": {
            "threads": threads,

            "memory_limit": memory_limit,

            "duckdb_version": duckdb.__version__
        },

        "passed": not issues,

        "issues": issues,

        "warnings": warnings,

        "file_count": len(files),

        "total_size_bytes": sum(
            report["size_bytes"]
            for report in file_reports
        ),

        "metadata_rows": metadata_rows,

        "misaligned_timestamps": (
            misaligned_timestamps
        ),

        "observed_utc_dates": len(observed_dates),

        "quality": quality,

        "duplicates": duplicates,

        "files": file_reports,

        "daily_coverage": coverage
    }

def save_audit_report(
    report: dict,
    destination: Path
) -> Path:

    from datetime import date
    import os
    import tempfile

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    def encode(value):

        if isinstance(value, (datetime, date)):
            return value.isoformat()

        raise TypeError(
            f"Unsupported report type: {type(value)}"
        )

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",

            dir=destination.parent,

            prefix=".audit-",

            suffix=".tmp",

            delete=False
        ) as file:

            temporary = Path(file.name)

            json.dump(
                report,

                file,

                indent=2,

                sort_keys=True,

                default=encode,

                allow_nan=False
            )

            file.write("\n")

            file.flush()

            os.fsync(file.fileno())

        os.replace(
            temporary,
            destination
        )

    finally:

        if temporary is not None:

            temporary.unlink(
                missing_ok=True
            )

    return destination