from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .config import FPTConfig, validate_integer
from .context import MarketRegime
from .setups import FPTSetup, SetupKind


class TargetMode(str, Enum):
    FIXED_DISTANCE = "fixed_distance"
    FIXED_RATIO = "fixed_ratio"
    FAIR_VALUE_FRACTION = "fair_value_fraction"


class TargetAnchor(str, Enum):
    FILL_RELATIVE = "fill_relative"
    SIGNAL_PRICE = "signal_price"


@dataclass(frozen=True)
class BracketConfig:

    continuation_target_mode: TargetMode = (
        TargetMode.FIXED_DISTANCE
    )

    reversion_target_mode: TargetMode = (
        TargetMode.FIXED_DISTANCE
    )

    # 1.52R = 15,200 basis points.
    reward_risk_bps: int = 15_200

    # 75% = 7,500 basis points.
    fair_capture_bps: int = 7_500

    minimum_target_ticks: int = 1

    # Zero disables the minimum RRR filter.
    minimum_reward_risk_bps: int = 0

    scale_opening_bracket: bool = True

    def __post_init__(self):

        for name in (
            "continuation_target_mode",
            "reversion_target_mode"
        ):
            if not isinstance(
                getattr(self, name), TargetMode
            ):
                raise TypeError(f"Invalid {name}")

        if (
            self.continuation_target_mode
            is TargetMode.FAIR_VALUE_FRACTION
        ):
            raise ValueError(
                "Continuation requires a non-reversion "
                "target policy"
            )

        validate_integer(
            "reward_risk_bps",
            self.reward_risk_bps,
            1
        )

        validate_integer(
            "fair_capture_bps",
            self.fair_capture_bps,
            1
        )

        if self.fair_capture_bps > 10_000:
            raise ValueError(
                "Fair capture cannot exceed 100%"
            )

        validate_integer(
            "minimum_target_ticks",
            self.minimum_target_ticks,
            1
        )

        validate_integer(
            "minimum_reward_risk_bps",
            self.minimum_reward_risk_bps,
            0
        )

        if type(self.scale_opening_bracket) is not bool:
            raise TypeError(
                "scale_opening_bracket must be boolean"
            )


BRACKET_FIXED = BracketConfig()

BRACKET_FIXED_RATIO = BracketConfig(
    continuation_target_mode=TargetMode.FIXED_RATIO,
    reversion_target_mode=TargetMode.FIXED_RATIO
)

BRACKET_ADAPTIVE = BracketConfig(
    reversion_target_mode=TargetMode.FAIR_VALUE_FRACTION,
    fair_capture_bps=7_500
)

@dataclass(frozen=True)
class BracketGeometry:

    entry_price_ticks: int
    direction_sign: int

    stop_distance_ticks: int
    target_distance_ticks: int

    def __post_init__(self):

        if (
            type(self.direction_sign) is not int
            or self.direction_sign not in (-1, 1)
        ):
            raise ValueError("Invalid direction sign")

        for name in (
            "entry_price_ticks",
            "stop_distance_ticks",
            "target_distance_ticks"
        ):
            validate_integer(
                name, getattr(self, name), 1
            )

    @property
    def stop_price_ticks(self) -> int:
        return (
            self.entry_price_ticks
            - self.direction_sign
            * self.stop_distance_ticks
        )

    @property
    def target_price_ticks(self) -> int:
        return (
            self.entry_price_ticks
            + self.direction_sign
            * self.target_distance_ticks
        )

    @property
    def reward_risk(self) -> Fraction:
        return Fraction(
            self.target_distance_ticks,
            self.stop_distance_ticks
        )


@dataclass(frozen=True)
class BracketPlan:

    setup: FPTSetup

    target_mode: TargetMode
    anchor: TargetAnchor

    signal_geometry: BracketGeometry

    policy: BracketConfig

    @property
    def reward_risk(self) -> Fraction:
        return self.signal_geometry.reward_risk

    @property
    def target_price_ticks(self) -> int:
        return self.signal_geometry.target_price_ticks

    @property
    def stop_distance_ticks(self) -> int:
        return self.signal_geometry.stop_distance_ticks

    @property
    def target_distance_ticks(self) -> int:
        return self.signal_geometry.target_distance_ticks

class BracketRejection(str, Enum):

    NO_REVERSION_DISTANCE = "no_reversion_distance"

    TARGET_REACHED = "target_reached"

    TARGET_TOO_SMALL = "target_too_small"

    REWARD_RISK_TOO_LOW = "reward_risk_too_low"


@dataclass(frozen=True)
class BracketResolution:

    geometry: BracketGeometry | None

    rejection: BracketRejection | None = None

    def __post_init__(self):

        if (
            (self.geometry is None)
            == (self.rejection is None)
        ):
            raise ValueError(
                "Expected either geometry or rejection"
            )

    @property
    def accepted(self) -> bool:
        return self.geometry is not None


@dataclass(frozen=True)
class PlanResult:

    plan: BracketPlan | None

    rejection: BracketRejection | None = None

    def __post_init__(self):

        if (
            (self.plan is None)
            == (self.rejection is None)
        ):
            raise ValueError(
                "Expected either plan or rejection"
            )

    @property
    def accepted(self) -> bool:
        return self.plan is not None

def check_geometry(
    stop_ticks: int,
    target_ticks: int,
    policy: BracketConfig
) -> BracketRejection | None:

    if target_ticks < policy.minimum_target_ticks:
        return BracketRejection.TARGET_TOO_SMALL

    # target / stop >= minimum_ratio / 10_000
    if (
        target_ticks * 10_000
        < stop_ticks * policy.minimum_reward_risk_bps
    ):
        return BracketRejection.REWARD_RISK_TOO_LOW

    return None


def opening_multiplier(
    setup: FPTSetup,
    config: FPTConfig,
    policy: BracketConfig
) -> int:

    if not policy.scale_opening_bracket:
        return 1

    if setup.kind is not SetupKind.OPENING:
        return 1

    if setup.opening is None:
        raise ValueError("Missing opening features")

    if (
        setup.opening.body_ticks
        > config.opening.large_body_threshold_ticks
    ):
        return config.opening.large_body_multiplier

    return 1

def plan_bracket(
    setup: FPTSetup,
    config: FPTConfig,
    policy: BracketConfig = BRACKET_FIXED
) -> PlanResult:

    if not isinstance(setup, FPTSetup):
        raise TypeError("Expected FPTSetup")

    if not isinstance(config, FPTConfig):
        raise TypeError("Expected FPTConfig")

    if not isinstance(policy, BracketConfig):
        raise TypeError("Expected BracketConfig")

    if setup.regime is MarketRegime.CONTINUATION:
        mode = policy.continuation_target_mode

    elif setup.regime is MarketRegime.REVERSION:
        mode = policy.reversion_target_mode

    else:
        raise ValueError(
            "Cannot plan a closed-window setup"
        )

    multiplier = opening_multiplier(
        setup, config, policy
    )

    stop = (
        config.stop_distance_ticks * multiplier
    )

    anchor = TargetAnchor.FILL_RELATIVE

    if mode is TargetMode.FIXED_DISTANCE:

        target = (
            config.target_distance_ticks * multiplier
        )

    elif mode is TargetMode.FIXED_RATIO:

        target = (
            stop * policy.reward_risk_bps
        ) // 10_000

    elif mode is TargetMode.FAIR_VALUE_FRACTION:

        distance = setup.toward_fair_ticks

        if distance <= 0:
            return PlanResult(
                plan=None,
                rejection=(
                    BracketRejection.NO_REVERSION_DISTANCE
                )
            )

        target = (
            distance * policy.fair_capture_bps
        ) // 10_000

        anchor = TargetAnchor.SIGNAL_PRICE

    else:
        raise ValueError(
            f"Unsupported target mode: {mode}"
        )

    rejection = check_geometry(
        stop, target, policy
    )

    if rejection is not None:
        return PlanResult(
            plan=None,
            rejection=rejection
        )

    geometry = BracketGeometry(
        entry_price_ticks=setup.signal_price_ticks,

        direction_sign=setup.direction_sign,

        stop_distance_ticks=stop,

        target_distance_ticks=target
    )

    return PlanResult(
        plan=BracketPlan(
            setup=setup,

            target_mode=mode,

            anchor=anchor,

            signal_geometry=geometry,

            policy=policy
        )
    )

def resolve_bracket(
    plan: BracketPlan,
    entry_price_ticks: int
) -> BracketResolution:

    """
    Calculate geometry for a proposed entry price.

    This is a pure function. A rejected result
    does not cancel or erase an existing fill.
    """

    if not isinstance(plan, BracketPlan):
        raise TypeError("Expected BracketPlan")

    validate_integer(
        "entry_price_ticks",
        entry_price_ticks,
        1
    )

    direction = plan.setup.direction_sign

    stop = plan.stop_distance_ticks

    if plan.anchor is TargetAnchor.FILL_RELATIVE:

        target = plan.target_distance_ticks

    elif plan.anchor is TargetAnchor.SIGNAL_PRICE:

        target = direction * (
            plan.target_price_ticks
            - entry_price_ticks
        )

        if target <= 0:
            return BracketResolution(
                geometry=None,
                rejection=(
                    BracketRejection.TARGET_REACHED
                )
            )

    else:
        raise ValueError("Unknown target anchor")

    rejection = check_geometry(
        stop,
        target,
        plan.policy
    )

    if rejection is not None:
        return BracketResolution(
            geometry=None,
            rejection=rejection
        )

    return BracketResolution(
        geometry=BracketGeometry(
            entry_price_ticks=entry_price_ticks,

            direction_sign=direction,

            stop_distance_ticks=stop,

            target_distance_ticks=target
        )
    )

def generate_adaptive_plans(
    setup: FPTSetup,
    config: FPTConfig,
    *,
    stop_distances_ticks: tuple[int, ...],
    capture_fractions_bps: tuple[int, ...],
    base_policy: BracketConfig = BRACKET_ADAPTIVE
) -> tuple[PlanResult, ...]:

    from dataclasses import replace

    if setup.regime is not MarketRegime.REVERSION:
        raise ValueError(
            "Adaptive grid requires a reversion setup"
        )

    if (
        not stop_distances_ticks
        or not capture_fractions_bps
    ):
        raise ValueError("Empty bracket search space")

    results = []

    for stop in dict.fromkeys(stop_distances_ticks):

        candidate_config = replace(
            config,
            stop_distance_ticks=stop
        )

        for capture in dict.fromkeys(
            capture_fractions_bps
        ):

            candidate_policy = replace(
                base_policy,

                reversion_target_mode=(
                    TargetMode.FAIR_VALUE_FRACTION
                ),

                fair_capture_bps=capture
            )

            results.append(
                plan_bracket(
                    setup,
                    candidate_config,
                    candidate_policy
                )
            )

    return tuple(results)

