from dataclasses import dataclass
from datetime import datetime

from ...market import (
    OHLCVBar,
    BarInterval
)

from ..snapshot import MarketSnapshot

from .config import (
    StructureConfig,
    StructureMode,
    StructureConfirmation
)

from .context import DirectionalBias


@dataclass(frozen=True)
class StructureLevel:

    price_ticks: int

    origin_at: datetime

    known_at: datetime


@dataclass(frozen=True)
class LevelFeatures:

    level: StructureLevel

    close_break_ticks: int

    wick_break_ticks: int

    prior_close_break_ticks: int | None

    prior_wick_break_ticks: int | None


@dataclass(frozen=True)
class StructureFeatures:

    bullish: LevelFeatures | None

    bearish: LevelFeatures | None

    prior_bars_used: int

    gap_encountered: bool


def structure_history(
    snapshot: MarketSnapshot,
    config: StructureConfig
) -> tuple[tuple[OHLCVBar, ...], bool]:

    if not isinstance(snapshot, MarketSnapshot):

        raise TypeError("Expected MarketSnapshot")

    if not isinstance(config, StructureConfig):

        raise TypeError("Expected StructureConfig")

    limit = (
        config.lookback_bars

        if config.mode is StructureMode.ROLLING

        else config.swing_search_bars
    )

    # Include the current decision candle.
    # Only the preceding candles may define structure.

    bars = snapshot.completed_bars[-(limit + 1):]

    if not bars:

        return (), False

    if bars[-1].end_timestamp != snapshot.as_of:

        raise ValueError(
            "Latest candle does not match decision time"
        )

    gap_encountered = False

    suffix_start = 0

    for i, bar in enumerate(bars):

        if bar.interval is not BarInterval.MINUTE_1:

            raise ValueError(
                "Structure requires one-minute bars"
            )

        if bar.symbol != snapshot.market_symbol:

            raise ValueError(
                "Structure contract mismatch"
            )

        if not (
            snapshot.window.start <= bar.timestamp

            < bar.end_timestamp <= snapshot.as_of

            <= snapshot.window.end
        ):

            raise ValueError(
                "Structure candle outside valid history"
            )

        if i == 0:

            continue

        previous = bars[i - 1]

        if previous.end_timestamp > bar.timestamp:

            raise ValueError(
                "Structure candles overlap "
                "or are unordered"
            )

        if previous.end_timestamp != bar.timestamp:

            gap_encountered = True

            suffix_start = i

    if config.require_contiguous:

        bars = bars[suffix_start:]

    return bars, gap_encountered

def rolling_levels(
    prior: tuple[OHLCVBar, ...],
    config: StructureConfig
):

    if len(prior) < config.lookback_bars:

        return None, None

    source = prior[-config.lookback_bars:]

    # Prefer the most recent observation when
    # multiple candles have identical extrema.

    high_bar = max(
        source,

        key=lambda bar: (
            bar.high_ticks,
            bar.timestamp
        )
    )

    low_bar = min(
        source,

        key=lambda bar: (
            bar.low_ticks,

            -bar.timestamp.timestamp()
        )
    )

    known_at = source[-1].end_timestamp

    bullish = StructureLevel(
        price_ticks=high_bar.high_ticks,

        origin_at=high_bar.timestamp,

        known_at=known_at
    )

    bearish = StructureLevel(
        price_ticks=low_bar.low_ticks,

        origin_at=low_bar.timestamp,

        known_at=known_at
    )

    return bullish, bearish

def confirmed_swing_levels(
    prior: tuple[OHLCVBar, ...],
    config: StructureConfig
):

    left = config.swing_left_bars

    right = config.swing_right_bars

    bullish = None

    bearish = None

    # Search backward from the most recent
    # pivot that could already be confirmed.
    #
    # The current decision candle is excluded
    # from the entire search.

    last_possible = len(prior) - right - 1

    for i in range(
        last_possible,
        left - 1,
        -1
    ):

        pivot = prior[i]

        neighbors = (
            prior[i - left:i]

            + prior[i + 1:i + right + 1]
        )

        known_at = (
            prior[i + right].end_timestamp
        )

        if bullish is None:

            if all(
                pivot.high_ticks > bar.high_ticks

                for bar in neighbors
            ):

                bullish = StructureLevel(
                    price_ticks=pivot.high_ticks,

                    origin_at=pivot.timestamp,

                    known_at=known_at
                )

        if bearish is None:

            if all(
                pivot.low_ticks < bar.low_ticks

                for bar in neighbors
            ):

                bearish = StructureLevel(
                    price_ticks=pivot.low_ticks,

                    origin_at=pivot.timestamp,

                    known_at=known_at
                )

        if bullish is not None and bearish is not None:

            break

    return bullish, bearish

def measure_level(
    level: StructureLevel | None,
    direction: DirectionalBias,
    prior: tuple[OHLCVBar, ...],
    current: OHLCVBar
) -> LevelFeatures | None:

    if level is None:

        return None

    if level.known_at > current.timestamp:

        raise ValueError(
            "Structure level was not known "
            "before the break candle"
        )

    # Previous observations occurring after
    # this reference became available.

    previous = tuple(
        bar

        for bar in prior

        if bar.timestamp >= level.known_at
    )

    if direction is DirectionalBias.LONG:

        close_break = (
            current.close_ticks
            - level.price_ticks
        )

        wick_break = (
            current.high_ticks
            - level.price_ticks
        )

        prior_close = max(
            (
                bar.close_ticks
                - level.price_ticks

                for bar in previous
            ),

            default=None
        )

        prior_wick = max(
            (
                bar.high_ticks
                - level.price_ticks

                for bar in previous
            ),

            default=None
        )

    elif direction is DirectionalBias.SHORT:

        close_break = (
            level.price_ticks
            - current.close_ticks
        )

        wick_break = (
            level.price_ticks
            - current.low_ticks
        )

        prior_close = max(
            (
                level.price_ticks
                - bar.close_ticks

                for bar in previous
            ),

            default=None
        )

        prior_wick = max(
            (
                level.price_ticks
                - bar.low_ticks

                for bar in previous
            ),

            default=None
        )

    else:

        raise ValueError(
            "Structure level requires a direction"
        )

    return LevelFeatures(
        level=level,

        close_break_ticks=close_break,

        wick_break_ticks=wick_break,

        prior_close_break_ticks=prior_close,

        prior_wick_break_ticks=prior_wick
    )

def measure_structure(
    snapshot: MarketSnapshot,
    config: StructureConfig = StructureConfig()
) -> StructureFeatures:

    bars, gap = structure_history(
        snapshot,
        config
    )

    if len(bars) < 2:

        return StructureFeatures(
            bullish=None,

            bearish=None,

            prior_bars_used=0,

            gap_encountered=gap
        )

    prior = bars[:-1]

    current = bars[-1]

    if config.mode is StructureMode.ROLLING:

        bullish, bearish = rolling_levels(
            prior,
            config
        )

    elif config.mode is StructureMode.SWING:

        bullish, bearish = confirmed_swing_levels(
            prior,
            config
        )

    else:

        raise ValueError(
            "Unsupported structure mode"
        )

    return StructureFeatures(
        bullish=measure_level(
            bullish,

            DirectionalBias.LONG,

            prior,

            current
        ),

        bearish=measure_level(
            bearish,

            DirectionalBias.SHORT,

            prior,

            current
        ),

        prior_bars_used=len(prior),

        gap_encountered=gap
    )

def qualifies_level(
    features: LevelFeatures | None,
    config: StructureConfig
) -> bool:

    if features is None:

        return False

    if config.confirmation is StructureConfirmation.CLOSE:

        penetration = features.close_break_ticks

        prior_penetration = (
            features.prior_close_break_ticks
        )

    elif config.confirmation is StructureConfirmation.WICK:

        penetration = features.wick_break_ticks

        prior_penetration = (
            features.prior_wick_break_ticks
        )

    else:

        raise ValueError(
            "Unsupported structure confirmation"
        )

    minimum = config.minimum_break_ticks

    if penetration < minimum:

        return False

    if (
        config.first_break_only

        and prior_penetration is not None

        and prior_penetration >= minimum
    ):

        return False

    return True


def structure_directions(
    features: StructureFeatures,
    config: StructureConfig
) -> tuple[DirectionalBias, ...]:

    if not isinstance(features, StructureFeatures):

        raise TypeError(
            "Expected StructureFeatures"
        )

    if not isinstance(config, StructureConfig):

        raise TypeError(
            "Expected StructureConfig"
        )

    directions = []

    if qualifies_level(
        features.bullish,
        config
    ):

        directions.append(
            DirectionalBias.LONG
        )

    if qualifies_level(
        features.bearish,
        config
    ):

        directions.append(
            DirectionalBias.SHORT
        )

    return tuple(directions)

