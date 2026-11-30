from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


REQUIRED_COLUMNS = (
    "ts_event",
    "rtype",
    "publisher_id",
    "instrument_id",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume"
)

PRICE_COLUMNS = ("open", "high", "low", "close")

# Quarterly NQ futures:
# H = March, M = June, U = September, Z = December
NQ_OUTRIGHT_PATTERN = r"NQ[HMUZ]\d{1,2}"

QUARTER_POINT_PATTERN = (
    r"\d+(?:\.(?:0+|250*|50*|750*))?"
)

CSV_DTYPES = {
    "ts_event": "string",
    "symbol": "string",
    "rtype": "int64",
    "publisher_id": "int64",
    "instrument_id": "int64",
    "volume": "int64",
    **{
        column: "string"
        for column in PRICE_COLUMNS
    }
}


class MarketDataError(ValueError):
    pass


def prices_to_ticks(
    prices: pd.Series
) -> pd.Series:
    valid = prices.str.fullmatch(
        QUARTER_POINT_PATTERN,
        na=False
    )

    if not valid.all():
        raise MarketDataError(
            "Invalid or off-tick NQ price"
        )

    values = prices.astype("float64")

    # Generous sanity boundary to detect incorrectly
    # configured fixed-point CSV price formatting.
    if not values.between(
        0,
        1_000_000,
        inclusive="neither"
    ).all():
        raise MarketDataError(
            "Price outside expected NQ range"
        )

    # Quarter-point values in this range are exactly
    # representable in binary floating point.
    return (values * 4).astype("int64")


def normalize_chunk(
    chunk: pd.DataFrame
) -> pd.DataFrame:
    missing = set(REQUIRED_COLUMNS) - set(chunk.columns)

    if missing:
        raise MarketDataError(
            f"Missing columns: {sorted(missing)}"
        )

    if not chunk["rtype"].eq(32).all():
        raise MarketDataError(
            "Expected OHLCV-1s records"
        )

    if chunk["symbol"].isna().any():
        raise MarketDataError(
            "Missing instrument symbol"
        )

    # Discard calendar spreads and other instruments.
    mask = chunk["symbol"].str.fullmatch(
        NQ_OUTRIGHT_PATTERN,
        na=False
    )

    data = chunk.loc[mask].copy()

    if data.empty:
        return pd.DataFrame()

    if data.isna().any().any():
        raise MarketDataError(
            "Missing values in outright records"
        )

    timestamps = data["ts_event"]

    if not timestamps.str.endswith(
        ("Z", "+00:00")
    ).all():
        raise MarketDataError(
            "Expected explicit UTC timestamps"
        )

    data["timestamp"] = pd.to_datetime(
        timestamps,
        format="ISO8601",
        utc=True,
        errors="raise"
    ).astype("datetime64[ns, UTC]")

    if not data["timestamp"].eq(
        data["timestamp"].dt.floor("s")
    ).all():
        raise MarketDataError(
            "Timestamp is not second-aligned"
        )

    for column in PRICE_COLUMNS:
        data[f"{column}_ticks"] = prices_to_ticks(
            data[column]
        )

    if (
        data[
            ["volume", "instrument_id", "publisher_id"]
        ] < 0
    ).any().any():
        raise MarketDataError(
            "Negative volume or identifier"
        )

    valid_range = (
        (data["high_ticks"] >= data["low_ticks"])
        & (data["open_ticks"] >= data["low_ticks"])
        & (data["open_ticks"] <= data["high_ticks"])
        & (data["close_ticks"] >= data["low_ticks"])
        & (data["close_ticks"] <= data["high_ticks"])
    )

    if not valid_range.all():
        raise MarketDataError(
            "Invalid OHLC price relationship"
        )

    return data[
        [
            "timestamp",
            "publisher_id",
            "instrument_id",
            "symbol",
            "open_ticks",
            "high_ticks",
            "low_ticks",
            "close_ticks",
            "volume"
        ]
    ]

def ingest_file(
    source: Path,
    destination: Path,
    *,
    chunk_size: int = 250_000
) -> tuple[int, int]:
    source = Path(source)
    destination = Path(destination)

    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("Invalid chunk size")

    if destination.exists():
        raise FileExistsError(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = destination.with_suffix(
        ".parquet.tmp"
    )

    if temporary.exists():
        raise FileExistsError(temporary)

    writer = None

    rows_read = 0
    rows_written = 0

    try:
        chunks = pd.read_csv(
            source,
            compression="infer",
            usecols=REQUIRED_COLUMNS,
            dtype=CSV_DTYPES,
            chunksize=chunk_size
        )

        for chunk in chunks:
            rows_read += len(chunk)

            normalized = normalize_chunk(chunk)

            if normalized.empty:
                continue

            table = pa.Table.from_pandas(
                normalized,
                preserve_index=False
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    temporary,
                    table.schema,
                    compression="zstd"
                )

            writer.write_table(table)

            rows_written += len(normalized)

        if writer is not None:
            writer.close()
            writer = None

        if rows_written == 0:
            raise MarketDataError(
                f"No NQ outright records found in {source}"
            )

        # Publish without replacing an existing file.
        temporary.hardlink_to(destination) if False else None

        # Create a destination hard link atomically.
        import os
        os.link(temporary, destination)

    finally:
        if writer is not None:
            writer.close()

        temporary.unlink(missing_ok=True)

    return rows_read, rows_written

