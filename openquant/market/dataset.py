from __future__ import annotations

import json

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import duckdb

from .aggregation import (
    CandleSeries,
    CoverageReport,
    aggregate_candles,
    measure_coverage
)

from .continuous import verify_audited_files

from .instruments import NQ

from .models import (
    OHLCVBar,
    BarInterval,
    normalize_timestamp
)


DEFAULT_ROOT = Path(
    "data/market/processed/nq/1s/initial-test"
)

DEFAULT_AUDIT = Path(
    "data/market/metadata/nq_1s_audit.json"
)

DEFAULT_INDEX = Path(
    "data/market/metadata/nq_session_index.json"
)


class HistoricalDatasetError(ValueError):
    pass


class SessionWindow(str, Enum):

    RESEARCH = "research"

    PREMARKET = "premarket"

    FULL_SESSION = "full_session"


def parse_timestamp(value: str) -> datetime:

    return normalize_timestamp(
        datetime.fromisoformat(value)
    )


def clip_segments(
    segments,
    start,
    end
) -> tuple:

    return tuple(
        (max(begin, start), min(stop, end))

        for begin, stop in segments

        if max(begin, start) < min(stop, end)
    )

@dataclass(frozen=True)
class HistoricalSession:

    trading_date: date

    symbol: str

    publisher_id: int

    instrument_id: int

    market_open: datetime

    market_close: datetime

    research_start: datetime

    research_end: datetime

    segments: tuple[
        tuple[datetime, datetime], ...
    ]

    rollover: bool

    _fair_price_ticks: int = field(repr=False)

    _fair_price_available_at: datetime = field(
        repr=False
    )

    _expected_research_candles: int = field(
        repr=False
    )

    _dataset: "HistoricalDataset" = field(
        repr=False,
        compare=False
    )

    def window_segments(
        self,
        window: SessionWindow
    ) -> tuple:

        if not isinstance(window, SessionWindow):

            raise TypeError("Invalid session window")

        if window is SessionWindow.FULL_SESSION:

            return self.segments

        if window is SessionWindow.PREMARKET:

            return clip_segments(
                self.segments,
                self.market_open,
                self.research_start
            )

        return clip_segments(
            self.segments,
            self.research_start,
            self.research_end
        )

    def fair_price_at(
        self,
        as_of: datetime
    ) -> Fraction | None:

        as_of = normalize_timestamp(as_of)

        if as_of < self._fair_price_available_at:

            return None

        return NQ.ticks_to_price(
            self._fair_price_ticks
        )

    def history(
        self,
        interval: BarInterval = BarInterval.SECOND_1,
        *,
        window: SessionWindow = SessionWindow.RESEARCH
    ) -> CandleSeries:

        """Retrospective access to historical candles."""

        return self._dataset._load_series(
            self,
            window,
            interval
        )

    def bars(
        self,
        interval: BarInterval = BarInterval.MINUTE_1,
        *,
        as_of: datetime,
        window: SessionWindow = SessionWindow.RESEARCH
    ) -> CandleSeries:

        """Return only candles completed by as_of."""

        return self.history(
            interval,
            window=window
        ).through(as_of)

    def coverage(
        self,
        *,
        window: SessionWindow = SessionWindow.RESEARCH
    ) -> CoverageReport:

        series = self.history(
            BarInterval.SECOND_1,
            window=window
        )

        return measure_coverage(
            series,
            segments=self.window_segments(window)
        )

def verify_index(
    index: dict,
    audit: dict
) -> None:

    payload = dict(index)

    expected = payload.pop(
        "index_fingerprint",
        None
    )

    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )

    actual = sha256(
        canonical.encode("utf-8")
    ).hexdigest()

    if actual != expected:

        raise HistoricalDatasetError(
            "Session index fingerprint mismatch"
        )

    if index.get("schema_version") != 1:

        raise HistoricalDatasetError(
            "Unsupported session index schema"
        )

    if (
        index["dataset_fingerprint"]
        != audit["dataset_fingerprint"]
    ):

        raise HistoricalDatasetError(
            "Session index belongs to a different dataset"
        )

    if index["calendar_review_required"] is not False:

        raise HistoricalDatasetError(
            "Session index requires calendar review"
        )

    if index["unassigned_candles"] != 0:

        raise HistoricalDatasetError(
            "Dataset contains unassigned candles"
        )

    if (
        index["assigned_candles"]
        != audit["quality"]["total_rows"]
    ):

        raise HistoricalDatasetError(
            "Session index candle count mismatch"
        )

SESSION_QUERY = """
SELECT
    "timestamp",
    open_ticks,
    high_ticks,
    low_ticks,
    close_ticks,
    volume

FROM bars

WHERE publisher_id = ?
  AND instrument_id = ?
  AND symbol = ?
  AND "timestamp" >= ?
  AND "timestamp" < ?

ORDER BY "timestamp"
"""


class HistoricalDataset:

    def __init__(
        self,
        *,
        connection,
        index: dict,
        cache_size: int
    ):

        self._connection = connection

        self._closed = False

        self._cache_size = cache_size

        self._cache = OrderedDict()

        self.dataset_fingerprint = (
            index["dataset_fingerprint"]
        )

        self.index_fingerprint = (
            index["index_fingerprint"]
        )

        self._records = {
            date.fromisoformat(record["trading_date"]):
                record

            for record in index["sessions"]
        }

        if len(self._records) != len(index["sessions"]):

            raise HistoricalDatasetError(
                "Duplicate session dates in index"
            )

        self._ready_dates = tuple(
            sorted(
                trading_date

                for trading_date, record
                in self._records.items()

                if record["status"] == "ready"
            )
        )

        if len(self._ready_dates) != index["ready_sessions"]:

            raise HistoricalDatasetError(
                "Research session count mismatch"
            )

    @classmethod
    def open(
        cls,
        root: Path = DEFAULT_ROOT,
        *,
        audit_path: Path = DEFAULT_AUDIT,
        index_path: Path = DEFAULT_INDEX,
        threads: int = 4,
        cache_size: int = 4
    ) -> "HistoricalDataset":

        if type(threads) is not int or threads < 1:

            raise ValueError("Invalid thread count")

        if type(cache_size) is not int or cache_size < 1:

            raise ValueError("Invalid cache size")

        root = Path(root).resolve()

        audit = json.loads(
            Path(audit_path).read_text(
                encoding="utf-8"
            )
        )

        index = json.loads(
            Path(index_path).read_text(
                encoding="utf-8"
            )
        )

        verify_index(index, audit)

        files = verify_audited_files(
            root,
            audit
        )

        connection = duckdb.connect(
            database=":memory:",

            config={
                "threads": str(threads),
                "memory_limit": "2GB"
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

            return cls(
                connection=connection,
                index=index,
                cache_size=cache_size
            )

        except BaseException:

            connection.close()

            raise

    def _require_open(self):

        if self._closed:

            raise HistoricalDatasetError(
                "Historical dataset is closed"
            )

    def close(self):

        if not self._closed:

            self._cache.clear()

            self._connection.close()

            self._closed = True

    def __enter__(self):

        self._require_open()

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()

    @property
    def ready_dates(self) -> tuple[date, ...]:

        return self._ready_dates

    def get_session(
        self,
        trading_date: date
    ) -> HistoricalSession:

        self._require_open()

        if type(trading_date) is not date:

            raise TypeError("Expected trading date")

        record = self._records.get(trading_date)

        if record is None:

            raise KeyError(
                f"Unknown trading date: {trading_date}"
            )

        if record["status"] != "ready":

            raise HistoricalDatasetError(
                f"Session {trading_date} is not ready: "
                f"{record['status']}"
            )

        return HistoricalSession(
            trading_date=trading_date,

            symbol=record["symbol"],

            publisher_id=record["publisher_id"],

            instrument_id=record["instrument_id"],

            market_open=parse_timestamp(
                record["market_open"]
            ),

            market_close=parse_timestamp(
                record["market_close"]
            ),

            research_start=parse_timestamp(
                record["research_start"]
            ),

            research_end=parse_timestamp(
                record["research_end"]
            ),

            segments=tuple(
                (
                    parse_timestamp(start),
                    parse_timestamp(end)
                )

                for start, end in record["segments"]
            ),

            rollover=record["rollover"],

            _fair_price_ticks=record["fair_price_ticks"],

            _fair_price_available_at=parse_timestamp(
                record["fair_price_available_at"]
            ),

            _expected_research_candles=(
                record["research_candles"]
            ),

            _dataset=self
        )

    def iter_sessions(
        self,
        *,
        start: date | None = None,
        end: date | None = None
    ):

        self._require_open()

        if (
            start is not None
            and end is not None
            and start > end
        ):

            raise ValueError("Invalid date range")

        for trading_date in self.ready_dates:

            if start is not None and trading_date < start:
                continue

            if end is not None and trading_date > end:
                continue

            yield self.get_session(trading_date)

    def _cache_get(self, key):

        if key not in self._cache:
            return None

        self._cache.move_to_end(key)

        return self._cache[key]

    def _cache_put(
        self,
        key,
        series: CandleSeries
    ):

        self._cache[key] = series

        self._cache.move_to_end(key)

        while len(self._cache) > self._cache_size:

            self._cache.popitem(last=False)

    def _read_seconds(
        self,
        session: HistoricalSession,
        window: SessionWindow
    ) -> CandleSeries:

        segments = session.window_segments(window)

        candles = []

        for start, end in segments:

            rows = self._connection.execute(
                SESSION_QUERY,

                [
                    session.publisher_id,
                    session.instrument_id,
                    session.symbol,
                    start,
                    end
                ]
            ).fetchall()

            candles.extend(
                OHLCVBar(
                    timestamp=row[0],

                    symbol=session.symbol,

                    interval=BarInterval.SECOND_1,

                    open_ticks=row[1],

                    high_ticks=row[2],

                    low_ticks=row[3],

                    close_ticks=row[4],

                    volume=row[5]
                )

                for row in rows
            )

        candles = tuple(candles)

        if window is SessionWindow.RESEARCH:

            if len(candles) != (
                session._expected_research_candles
            ):

                raise HistoricalDatasetError(
                    "Research candle count differs from index"
                )

            if (
                not candles

                or candles[0].timestamp
                != session.research_start

                or candles[0].open_ticks
                != session._fair_price_ticks
            ):

                raise HistoricalDatasetError(
                    "Fair price differs from index"
                )

        return aggregate_candles(
            candles,

            BarInterval.SECOND_1,

            segments=segments
        )

    def _load_series(
        self,
        session: HistoricalSession,
        window: SessionWindow,
        interval: BarInterval
    ) -> CandleSeries:

        self._require_open()

        if not isinstance(window, SessionWindow):

            raise TypeError("Invalid session window")

        if not isinstance(interval, BarInterval):

            raise TypeError("Invalid bar interval")

        key = (
            session.trading_date,
            window,
            interval
        )

        cached = self._cache_get(key)

        if cached is not None:

            return cached

        if interval is BarInterval.SECOND_1:

            series = self._read_seconds(
                session,
                window
            )

        else:

            source = self._load_series(
                session,
                window,
                BarInterval.SECOND_1
            )

            series = aggregate_candles(
                source.bars,

                interval,

                segments=session.window_segments(window)
            )

        self._cache_put(
            key,
            series
        )

        return series
    
    def partitions(self) -> DatasetPartitions:

        return partition_dates(
            self.ready_dates
        )
        return series

@dataclass(frozen=True)
class DatasetPartitions:

    development: tuple[date, ...]

    validation: tuple[date, ...]

    holdout: tuple[date, ...]

    @property
    def total_sessions(self) -> int:

        return (
            len(self.development)
            + len(self.validation)
            + len(self.holdout)
        )


def partition_dates(
    dates: tuple[date, ...]
) -> DatasetPartitions:

    if len(dates) < 5:

        raise ValueError(
            "At least five sessions are required"
        )

    if any(
        type(value) is not date
        for value in dates
    ):

        raise TypeError("Expected trading dates")

    if dates != tuple(sorted(set(dates))):

        raise ValueError(
            "Dates must be unique and chronological"
        )

    development_end = len(dates) * 3 // 5

    validation_end = len(dates) * 4 // 5

    return DatasetPartitions(
        development=dates[:development_end],

        validation=dates[
            development_end:validation_end
        ],

        holdout=dates[validation_end:]
    )

