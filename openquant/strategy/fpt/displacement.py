from dataclasses import dataclass
from fractions import Fraction

from ...market import (
    OHLCVBar,
    BarInterval
)

from ..snapshot import MarketSnapshot

from .config import (
    DisplacementConfig,
    DisplacementConfirmation
)

from .context import DirectionalBias


@dataclass(frozen=True)
class CandleFeatures:

    direction: DirectionalBias

    body_ticks: int

    range_ticks: int

    body_high_ticks: int

    body_low_ticks: int

    upper_wick_ticks: int

    lower_wick_ticks: int

    @property
    def body_to_range(self) -> Fraction | None:

        if self.range_ticks == 0:

            return None

        return Fraction(
            self.body_ticks,
            self.range_ticks
        )


def measure_candle(
    bar: OHLCVBar
) -> CandleFeatures:

    if not isinstance(bar, OHLCVBar):

        raise TypeError("Expected OHLCVBar")

    opening = bar.open_ticks
    closing = bar.close_ticks

    if closing > opening:

        direction = DirectionalBias.LONG

    elif closing < opening:

        direction = DirectionalBias.SHORT

    else:

        direction = DirectionalBias.NEUTRAL

    body_high = max(opening, closing)

    body_low = min(opening, closing)

    return CandleFeatures(
        direction=direction,

        body_ticks=abs(closing - opening),

        range_ticks=(
            bar.high_ticks - bar.low_ticks
        ),

        body_high_ticks=body_high,

        body_low_ticks=body_low,

        upper_wick_ticks=(
            bar.high_ticks - body_high
        ),

        lower_wick_ticks=(
            body_low - bar.low_ticks
        )
    )

@dataclass(frozen=True)
class DisplacementFeatures:

    previous: CandleFeatures

    current: CandleFeatures

    contiguous: bool

    close_beyond_body_ticks: int | None

    close_beyond_wick_ticks: int | None

    @property
    def direction(self) -> DirectionalBias:

        return self.current.direction

    @property
    def body_ratio(self) -> Fraction | None:

        if self.previous.body_ticks == 0:

            return None

        return Fraction(
            self.current.body_ticks,
            self.previous.body_ticks
        )

    @property
    def breaks_previous_body(self) -> bool:

        return (
            self.close_beyond_body_ticks is not None

            and self.close_beyond_body_ticks > 0
        )

    @property
    def breaks_previous_wick(self) -> bool:

        return (
            self.close_beyond_wick_ticks is not None

            and self.close_beyond_wick_ticks > 0
        )


def measure_displacement(
    snapshot: MarketSnapshot
) -> DisplacementFeatures | None:

    if not isinstance(snapshot, MarketSnapshot):

        raise TypeError("Expected MarketSnapshot")

    if len(snapshot.completed_bars) < 2:

        return None

    previous, current = (
        snapshot.completed_bars[-2:]
    )

    for bar in (previous, current):

        if bar.interval is not BarInterval.MINUTE_1:

            raise ValueError(
                "Displacement requires one-minute bars"
            )

        if bar.symbol != snapshot.market_symbol:

            raise ValueError(
                "Displacement contract mismatch"
            )

    if current.end_timestamp != snapshot.as_of:

        raise ValueError(
            "Latest candle does not match decision time"
        )

    if previous.end_timestamp > current.timestamp:

        raise ValueError(
            "Displacement candles overlap "
            "or are unordered"
        )

    previous_features = measure_candle(previous)

    current_features = measure_candle(current)

    direction = current_features.direction

    body_break = None

    wick_break = None

    if direction is DirectionalBias.LONG:

        body_break = (
            current.close_ticks

            - previous_features.body_high_ticks
        )

        wick_break = (
            current.close_ticks
            - previous.high_ticks
        )

    elif direction is DirectionalBias.SHORT:

        body_break = (
            previous_features.body_low_ticks

            - current.close_ticks
        )

        wick_break = (
            previous.low_ticks
            - current.close_ticks
        )

    return DisplacementFeatures(
        previous=previous_features,

        current=current_features,

        contiguous=(
            previous.end_timestamp
            == current.timestamp
        ),

        close_beyond_body_ticks=body_break,

        close_beyond_wick_ticks=wick_break
    )

def qualifies_displacement(
    features: DisplacementFeatures,
    config: DisplacementConfig
) -> bool:

    if not isinstance(
        features,
        DisplacementFeatures
    ):

        raise TypeError(
            "Expected DisplacementFeatures"
        )

    if not isinstance(
        config,
        DisplacementConfig
    ):

        raise TypeError(
            "Expected DisplacementConfig"
        )

    if features.direction is DirectionalBias.NEUTRAL:

        return False

    if (
        config.require_contiguous

        and not features.contiguous
    ):

        return False

    current_body = features.current.body_ticks

    previous_body = features.previous.body_ticks

    if current_body < config.minimum_body_ticks:

        return False

    # Exact integer comparison:
    #
    # current_body / previous_body
    #     > threshold_bps / 10_000

    if (
        current_body * 10_000

        <= previous_body
        * config.body_ratio_threshold_bps
    ):

        return False

    confirmation = config.confirmation

    if confirmation is DisplacementConfirmation.NONE:

        return True

    if confirmation is DisplacementConfirmation.BODY:

        return features.breaks_previous_body

    if confirmation is DisplacementConfirmation.WICK:

        return features.breaks_previous_wick

    raise ValueError(
        "Unsupported displacement confirmation"
    )


