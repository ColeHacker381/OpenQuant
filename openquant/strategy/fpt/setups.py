from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Iterator
from datetime import date, datetime, timedelta

from ...market import OHLCVBar, BarInterval

from ...market.windows import WindowHistory

from ..snapshot import (
    MarketSnapshot,
    iter_market_snapshots
)

from .config import (
    EntryMode,
    FPTConfig
)

from .context import (
    FPTContext,
    DirectionalBias,
    MarketRegime,
    analyze_context
)

from .displacement import (
    DisplacementFeatures,
    measure_displacement,
    qualifies_displacement
)

from .structure import (
    StructureFeatures,
    measure_structure,
    structure_directions
)

from .opening import (
    OpeningCandidate,
    detect_opening_candidate
)


class SetupKind(str, Enum):

    OPENING = "opening"

    DISPLACEMENT = "displacement"

    STRUCTURE = "structure"

    BOTH = "both"


@dataclass(frozen=True)
class FPTSetup:

    timestamp: datetime

    trading_date: date

    window: str

    window_end: datetime

    market_symbol: str

    direction: DirectionalBias

    kind: SetupKind

    context: FPTContext

    signal_bar: OHLCVBar

    opening: OpeningCandidate | None

    displacement: DisplacementFeatures | None

    structure: StructureFeatures | None

    displacement_aligned: bool

    structure_aligned: bool

    @property
    def regime(self) -> MarketRegime:

        return self.context.regime

    @property
    def signal_price_ticks(self) -> int:

        return self.context.current_price_ticks

    @property
    def fair_price_ticks(self) -> int:

        price = self.context.fair_price_ticks

        if price is None:

            raise ValueError(
                "Setup has no fair-price reference"
            )

        return price

    @property
    def direction_sign(self) -> int:

        if self.direction is DirectionalBias.LONG:

            return 1

        if self.direction is DirectionalBias.SHORT:

            return -1

        raise ValueError(
            "Setup must have a directional bias"
        )

    @property
    def fair_distance_ticks(self) -> int:

        return abs(
            self.fair_price_ticks
            - self.signal_price_ticks
        )

    @property
    def toward_fair_ticks(self) -> int:

        return self.direction_sign * (
            self.fair_price_ticks
            - self.signal_price_ticks
        )

    @property
    def reversion_distance_ticks(self) -> int:

        return max(
            0,
            self.toward_fair_ticks
        )

    @property
    def seconds_remaining(self) -> int:

        return (
            self.window_end - self.timestamp
        ) // timedelta(seconds=1)

    @property
    def key(self) -> tuple:

        return (
            self.trading_date,
            self.window,
            self.market_symbol,
            self.timestamp,
            self.direction
        )


def qualifies_entry(
    mode: EntryMode,
    displacement_aligned: bool,
    structure_aligned: bool
) -> bool:

    if mode is EntryMode.DISPLACEMENT:

        return displacement_aligned

    if mode is EntryMode.STRUCTURE:

        return structure_aligned

    if mode is EntryMode.EITHER:

        return (
            displacement_aligned
            or structure_aligned
        )

    if mode is EntryMode.BOTH:

        return (
            displacement_aligned
            and structure_aligned
        )

    raise ValueError(
        f"Unsupported entry mode: {mode}"
    )


def classify_setup(
    displacement_aligned: bool,
    structure_aligned: bool
) -> SetupKind:

    if displacement_aligned and structure_aligned:

        return SetupKind.BOTH

    if displacement_aligned:

        return SetupKind.DISPLACEMENT

    if structure_aligned:

        return SetupKind.STRUCTURE

    raise ValueError(
        "Cannot classify unqualified setup"
    )

def detect_setup(
    snapshot: MarketSnapshot,
    config: FPTConfig = FPTConfig()
) -> FPTSetup | None:

    """
    Detect at most one FPT market setup using
    only the supplied completed market snapshot.

    No position sizing, execution feedback,
    bracket construction or account information
    is used.
    """

    if not isinstance(snapshot, MarketSnapshot):

        raise TypeError("Expected MarketSnapshot")

    if not isinstance(config, FPTConfig):

        raise TypeError("Expected FPTConfig")

    if not snapshot.completed_bars:

        return None

    bar = snapshot.latest_bar

    if bar.interval is not BarInterval.MINUTE_1:

        raise ValueError(
            "FPT requires one-minute decision candles"
        )

    if bar.end_timestamp != snapshot.as_of:

        raise ValueError(
            "Decision candle is not current"
        )

    if bar.symbol != snapshot.market_symbol:

        raise ValueError(
            "FPT decision contract mismatch"
        )

    if bar.timestamp < snapshot.window.start:

        raise ValueError(
            "Decision candle precedes window"
        )

    context = analyze_context(
        snapshot,
        config
    )

    if context.regime is MarketRegime.CLOSED:

        return None

    if context.fair_price_ticks is None:

        return None

    # Opening continuation is an independent
    # entry mechanism.

    opening = detect_opening_candidate(
        snapshot,
        config
    )

    if opening is not None:

        return FPTSetup(
            timestamp=snapshot.as_of,

            trading_date=snapshot.window.trading_date,

            window=snapshot.window.name,

            window_end=snapshot.window.end,

            market_symbol=snapshot.market_symbol,

            direction=opening.direction,

            kind=SetupKind.OPENING,

            context=context,

            signal_bar=bar,

            opening=opening,

            displacement=None,

            structure=None,

            displacement_aligned=False,

            structure_aligned=False
        )

    # Technical entries are subject to the
    # configured regime restrictions.

    if (
        context.regime is MarketRegime.CONTINUATION

        and not config.entry.allow_continuation_technical
    ):

        return None

    if (
        context.regime is MarketRegime.REVERSION

        and not config.entry.allow_reversion
    ):

        return None

    if not context.has_directional_bias:

        return None

    displacement = measure_displacement(
        snapshot
    )

    structure = measure_structure(
        snapshot,
        config.structure
    )

    displacement_aligned = (
        displacement is not None

        and displacement.direction is context.bias

        and qualifies_displacement(
            displacement,
            config.displacement
        )
    )

    directions = structure_directions(
        structure,
        config.structure
    )

    # A dual-direction wick break does not
    # qualify as unambiguous structure.

    structure_aligned = (
        len(directions) == 1

        and directions[0] is context.bias
    )

    if not qualifies_entry(
        config.entry.mode,

        displacement_aligned,

        structure_aligned
    ):

        return None

    kind = classify_setup(
        displacement_aligned,

        structure_aligned
    )

    return FPTSetup(
        timestamp=snapshot.as_of,

        trading_date=snapshot.window.trading_date,

        window=snapshot.window.name,

        window_end=snapshot.window.end,

        market_symbol=snapshot.market_symbol,

        direction=context.bias,

        kind=kind,

        context=context,

        signal_bar=bar,

        opening=None,

        displacement=displacement,

        structure=structure,

        displacement_aligned=displacement_aligned,

        structure_aligned=structure_aligned
    )

def iter_setups(
    history: WindowHistory,
    config: FPTConfig = FPTConfig()
) -> Iterator[FPTSetup]:

    for snapshot in iter_market_snapshots(
        history,
        BarInterval.MINUTE_1
    ):

        if snapshot.as_of >= history.window.end:

            break

        setup = detect_setup(
            snapshot,
            config
        )

        if setup is not None:

            yield setup