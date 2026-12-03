from dataclasses import dataclass
from datetime import datetime, timedelta

from ...market import BarInterval

from ..snapshot import MarketSnapshot

from .config import FPTConfig

from .context import (
    DirectionalBias,
    MarketRegime,
    classify_regime
)

from .displacement import measure_candle


@dataclass(frozen=True)
class OpeningCandidate:

    timestamp: datetime

    direction: DirectionalBias

    body_ticks: int

    signal_price_ticks: int

    fair_price_ticks: int


def detect_opening_candidate(
    snapshot: MarketSnapshot,
    config: FPTConfig
) -> OpeningCandidate | None:

    if not isinstance(snapshot, MarketSnapshot):

        raise TypeError("Expected MarketSnapshot")

    if not isinstance(config, FPTConfig):

        raise TypeError("Expected FPTConfig")

    if not config.opening.enabled:

        return None

    if classify_regime(
        snapshot,
        config
    ) is not MarketRegime.CONTINUATION:

        return None

    # Only the first completed candle can
    # produce an opening continuation setup.

    if len(snapshot.completed_bars) != 1:

        return None

    bar = snapshot.latest_bar

    if bar.interval is not BarInterval.MINUTE_1:

        raise ValueError(
            "Opening strategy requires one-minute bars"
        )

    if bar.symbol != snapshot.market_symbol:

        raise ValueError(
            "Opening candle contract mismatch"
        )

    if bar.timestamp != snapshot.window.start:

        return None

    expected_decision_time = (
        snapshot.window.start

        + timedelta(minutes=1)
    )

    if (
        snapshot.as_of != expected_decision_time

        or bar.end_timestamp != snapshot.as_of
    ):

        return None

    if snapshot.fair_price_ticks is None:

        return None

    # This component currently uses the
    # exact fixed-opening fair-price model.

    if bar.open_ticks != snapshot.fair_price_ticks:

        raise ValueError(
            "Opening candle and fair price disagree"
        )

    features = measure_candle(bar)

    if features.direction is DirectionalBias.NEUTRAL:

        return None

    if (
        features.body_ticks
        < config.opening.minimum_body_ticks
    ):

        return None

    return OpeningCandidate(
        timestamp=snapshot.as_of,

        direction=features.direction,

        body_ticks=features.body_ticks,

        signal_price_ticks=bar.close_ticks,

        fair_price_ticks=snapshot.fair_price_ticks
    )

def opening_bracket_ticks(
    candidate: OpeningCandidate,
    config: FPTConfig
) -> tuple[int, int]:

    """
    Return the fixed opening-bracket baseline.

    This is an experimental execution policy,
    separate from opening setup detection.
    """

    if not isinstance(candidate, OpeningCandidate):

        raise TypeError(
            "Expected OpeningCandidate"
        )

    if not isinstance(config, FPTConfig):

        raise TypeError("Expected FPTConfig")

    multiplier = 1

    if (
        candidate.body_ticks

        > config.opening.large_body_threshold_ticks
    ):

        multiplier = (
            config.opening.large_body_multiplier
        )

    return (
        config.stop_distance_ticks * multiplier,

        config.target_distance_ticks * multiplier
    )