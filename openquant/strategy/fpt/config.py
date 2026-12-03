from dataclasses import dataclass, field
from enum import Enum


class StructureMode(str, Enum):

    ROLLING = "rolling"

    SWING = "swing"


class StructureConfirmation(str, Enum):

    CLOSE = "close"

    WICK = "wick"


def validate_integer(name, value, minimum):

    if type(value) is not int or value < minimum:

        raise ValueError(
            f"{name} must be an integer "
            f"greater than or equal to {minimum}"
        )


class DisplacementConfirmation(str, Enum):

    NONE = "none"

    BODY = "body"

    WICK = "wick"


@dataclass(frozen=True)
class DisplacementConfig:

    body_ratio_threshold_bps: int = 10_000

    minimum_body_ticks: int = 1

    confirmation: DisplacementConfirmation = (
        DisplacementConfirmation.BODY
    )

    require_contiguous: bool = True

    def __post_init__(self):

        validate_integer(
            "body_ratio_threshold_bps",
            self.body_ratio_threshold_bps,
            0
        )

        validate_integer(
            "minimum_body_ticks",
            self.minimum_body_ticks,
            1
        )

        if not isinstance(
            self.confirmation,
            DisplacementConfirmation
        ):

            raise TypeError(
                "Invalid displacement confirmation"
            )

        if type(self.require_contiguous) is not bool:

            raise TypeError(
                "require_contiguous must be boolean"
            )


@dataclass(frozen=True)
class OpeningConfig:

    enabled: bool = False

    large_body_threshold_ticks: int = 100

    large_body_multiplier: int = 2

    minimum_body_ticks: int = 1

    def __post_init__(self):

        if type(self.enabled) is not bool:

            raise TypeError(
                "Opening enabled must be boolean"
            )

        validate_integer(
            "large_body_threshold_ticks",
            self.large_body_threshold_ticks,
            1
        )

        validate_integer(
            "minimum_body_ticks",

            self.minimum_body_ticks,

            1
        )

        validate_integer(
            "large_body_multiplier",
            self.large_body_multiplier,
            1
        )



@dataclass(frozen=True)
class StructureConfig:

    mode: StructureMode = StructureMode.ROLLING

    confirmation: StructureConfirmation = (
        StructureConfirmation.CLOSE
    )

    # Rolling extrema parameters
    lookback_bars: int = 2

    # Confirmed swing parameters
    swing_left_bars: int = 2

    swing_right_bars: int = 2

    swing_search_bars: int = 30

    # Shared filters
    minimum_break_ticks: int = 1

    require_contiguous: bool = True

    first_break_only: bool = True

    def __post_init__(self):

        if not isinstance(self.mode, StructureMode):

            raise TypeError("Invalid structure mode")

        if not isinstance(
            self.confirmation,
            StructureConfirmation
        ):

            raise TypeError(
                "Invalid structure confirmation"
            )

        for name, minimum in (
            ("lookback_bars", 1),

            ("swing_left_bars", 1),

            ("swing_right_bars", 1),

            ("swing_search_bars", 3),

            ("minimum_break_ticks", 1)
        ):

            validate_integer(
                name,
                getattr(self, name),
                minimum
            )

        required = (
            self.swing_left_bars

            + self.swing_right_bars

            + 1
        )

        if self.swing_search_bars < required:

            raise ValueError(
                "Swing search cannot contain "
                "the required pivot candles"
            )

        for name in (
            "require_contiguous",
            "first_break_only"
        ):

            if type(getattr(self, name)) is not bool:

                raise TypeError(
                    f"{name} must be boolean"
                )

class EntryMode(str, Enum):

    DISPLACEMENT = "displacement"

    STRUCTURE = "structure"

    EITHER = "either"

    BOTH = "both"


@dataclass(frozen=True)
class EntryConfig:

    mode: EntryMode = EntryMode.BOTH

    allow_continuation_technical: bool = True

    allow_reversion: bool = True

    def __post_init__(self):

        if not isinstance(self.mode, EntryMode):

            raise TypeError("Invalid entry mode")

        for name in (
            "allow_continuation_technical",
            "allow_reversion"
        ):

            if type(getattr(self, name)) is not bool:

                raise TypeError(
                    f"{name} must be boolean"
                )

@dataclass(frozen=True)
class FPTConfig:

    continuation_minutes: int = 15

    minimum_fair_distance_ticks: int = 1

    stop_distance_ticks: int = 100

    target_distance_ticks: int = 152

    displacement: DisplacementConfig = field(
        default_factory=DisplacementConfig
    )

    opening: OpeningConfig = field(
        default_factory=OpeningConfig
    )

    structure: StructureConfig = field(
        default_factory=StructureConfig
    )

    entry: EntryConfig = field(
        default_factory=EntryConfig
    )

    def __post_init__(self):

        for name, minimum in (
            ("continuation_minutes", 0),

            ("minimum_fair_distance_ticks", 1),

            ("stop_distance_ticks", 1),

            ("target_distance_ticks", 1)
        ):

            validate_integer(
                name,
                getattr(self, name),
                minimum
            )

        if not isinstance(
            self.structure,
            StructureConfig
        ):

            raise TypeError(
                "Expected StructureConfig"
            )

        if not isinstance(
            self.entry,
            EntryConfig
        ):

            raise TypeError(
                "Expected EntryConfig"
            )

        if not isinstance(
            self.displacement,
            DisplacementConfig
        ):

            raise TypeError(
                "Expected DisplacementConfig"
            )

        if not isinstance(
            self.opening,
            OpeningConfig
        ):

            raise TypeError(
                "Expected OpeningConfig"
            )

    @property
    def reward_risk(self) -> float:

        return (
            self.target_distance_ticks
            / self.stop_distance_ticks
        )


# ==================================================
# Named research baselines
# ==================================================

FPT_LEGACY = FPTConfig(
    continuation_minutes=15,

    displacement=DisplacementConfig(
        confirmation=DisplacementConfirmation.BODY
    ),

    opening=OpeningConfig(
        enabled=False
    ),

    entry=EntryConfig(
        mode=EntryMode.BOTH,

        allow_continuation_technical=True
    )
)


FPT_UPDATED = FPTConfig(
    continuation_minutes=5,

    displacement=DisplacementConfig(
        confirmation=DisplacementConfirmation.NONE
    ),

    opening=OpeningConfig(
        enabled=True,

        large_body_threshold_ticks=100,

        large_body_multiplier=2
    ),

    entry=EntryConfig(
        mode=EntryMode.EITHER,

        allow_continuation_technical=False
    )
)