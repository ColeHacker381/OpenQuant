from dataclasses import dataclass

from enum import Enum

from ..snapshot import MarketSnapshot

from .config import FPTConfig


class MarketRegime(str, Enum):

    CONTINUATION = "continuation"

    REVERSION = "reversion"

    CLOSED = "closed"


class DirectionalBias(str, Enum):

    LONG = "long"

    SHORT = "short"

    NEUTRAL = "neutral"


class PriceLocation(str, Enum):

    ABOVE = "above"

    BELOW = "below"

    AT_FAIR_PRICE = "at_fair_price"

    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FPTContext:

    regime: MarketRegime

    bias: DirectionalBias

    location: PriceLocation

    fair_price_ticks: int | None

    current_price_ticks: int

    displacement_ticks: int | None

    elapsed_seconds: int

    @property
    def has_directional_bias(self) -> bool:

        return (
            self.bias
            is not DirectionalBias.NEUTRAL
        )


def classify_regime(
    snapshot: MarketSnapshot,
    config: FPTConfig
) -> MarketRegime:

    if snapshot.as_of < snapshot.window.start:

        raise ValueError(
            "Snapshot precedes strategy window"
        )

    if snapshot.as_of >= snapshot.window.end:

        return MarketRegime.CLOSED

    continuation_seconds = (
        config.continuation_minutes * 60
    )

    if snapshot.elapsed_seconds < continuation_seconds:

        return MarketRegime.CONTINUATION

    return MarketRegime.REVERSION


def classify_location(
    displacement_ticks: int | None
) -> PriceLocation:

    if displacement_ticks is None:

        return PriceLocation.UNKNOWN

    if displacement_ticks > 0:

        return PriceLocation.ABOVE

    if displacement_ticks < 0:

        return PriceLocation.BELOW

    return PriceLocation.AT_FAIR_PRICE


def determine_bias(
    regime: MarketRegime,
    displacement_ticks: int | None,
    config: FPTConfig
) -> DirectionalBias:

    if regime is MarketRegime.CLOSED:

        return DirectionalBias.NEUTRAL

    if displacement_ticks is None:

        return DirectionalBias.NEUTRAL

    if (
        abs(displacement_ticks)
        < config.minimum_fair_distance_ticks
    ):

        return DirectionalBias.NEUTRAL

    above = displacement_ticks > 0

    if regime is MarketRegime.CONTINUATION:

        return (
            DirectionalBias.LONG

            if above

            else DirectionalBias.SHORT
        )

    if regime is MarketRegime.REVERSION:

        return (
            DirectionalBias.SHORT

            if above

            else DirectionalBias.LONG
        )

    raise ValueError(
        f"Unsupported market regime: {regime}"
    )


def analyze_context(
    snapshot: MarketSnapshot,
    config: FPTConfig = FPTConfig()
) -> FPTContext:

    if not isinstance(snapshot, MarketSnapshot):

        raise TypeError("Expected MarketSnapshot")

    if not isinstance(config, FPTConfig):

        raise TypeError("Expected FPTConfig")

    regime = classify_regime(
        snapshot,
        config
    )

    displacement = (
        snapshot.displacement_from_fair_price_ticks
    )

    return FPTContext(
        regime=regime,

        bias=determine_bias(
            regime,
            displacement,
            config
        ),

        location=classify_location(
            displacement
        ),

        fair_price_ticks=(
            snapshot.fair_price_ticks
        ),

        current_price_ticks=snapshot.price_ticks,

        displacement_ticks=displacement,

        elapsed_seconds=snapshot.elapsed_seconds
    )