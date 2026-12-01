from .instruments import (
    FuturesInstrument,
    get_instrument,
    NQ,
    MNQ
)

from .models import (
    TradeTick,
    OHLCVBar,
    BarInterval
)

from .sessions import (
    ResearchSession,
    SessionConfig,
    build_session
)

__all__ = [
    "FuturesInstrument",
    "get_instrument",
    "NQ",
    "MNQ",
    "TradeTick",
    "OHLCVBar",
    "BarInterval",
    "ResearchSession",
    "SessionConfig",
    "build_session"
]

from .quality import (
    DatasetQualityError,
    audit_dataset,
    save_audit_report
)

__all__ += [
    "DatasetQualityError",
    "audit_dataset",
    "save_audit_report"
]

from .exchange_calendar import (
    ExchangeSession,
    build_exchange_sessions
)

from .continuous import (
    ContinuousIndexError,
    build_continuous_index
)

__all__ += [
    "ExchangeSession",
    "build_exchange_sessions",
    "ContinuousIndexError",
    "build_continuous_index"
]

from .aggregation import (
    CandleSeries,
    CandleGap,
    CoverageReport,
    aggregate_candles,
    measure_coverage,
    floor_timestamp
)

from .dataset import (
    HistoricalDataset,
    HistoricalDatasetError,
    HistoricalSession,
    SessionWindow,
    DatasetPartitions,
    partition_dates
)

__all__ += [
    "CandleSeries",
    "CandleGap",
    "CoverageReport",
    "aggregate_candles",
    "measure_coverage",
    "floor_timestamp",
    "HistoricalDataset",
    "HistoricalDatasetError",
    "HistoricalSession",
    "SessionWindow",
    "DatasetPartitions",
    "partition_dates"
]