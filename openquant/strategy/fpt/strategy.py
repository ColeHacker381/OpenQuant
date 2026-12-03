from collections import Counter

from ...execution import (
    TradeDirection,
    AnchoredTarget
)

from dataclasses import dataclass, replace

from .context import MarketRegime

from .selection import SetupFilter

from ..feedback import StrategyAccountView
from .setups import FPTSetup
from .brackets import PlanResult

from ..base import SignalIntent

from .config import FPTConfig, FPT_UPDATED

from .brackets import (
    BracketConfig,
    BracketPlan,
    TargetAnchor,
    BRACKET_FIXED,
    plan_bracket
)

from .setups import detect_setup


def intent_from_plan(
    plan: BracketPlan
) -> SignalIntent:

    if not isinstance(plan, BracketPlan):
        raise TypeError("Expected BracketPlan")

    anchored = None

    if plan.anchor is TargetAnchor.SIGNAL_PRICE:

        anchored = AnchoredTarget(
            price_ticks=plan.target_price_ticks,

            minimum_target_ticks=(
                plan.policy.minimum_target_ticks
            ),

            minimum_reward_risk_bps=(
                plan.policy.minimum_reward_risk_bps
            )
        )

    direction = (
        TradeDirection.LONG
        if plan.setup.direction_sign == 1
        else TradeDirection.SHORT
    )

    return SignalIntent(
        direction=direction,

        stop_distance_ticks=(
            plan.stop_distance_ticks
        ),

        target_distance_ticks=(
            plan.target_distance_ticks
        ),

        anchored_target=anchored
    )

@dataclass(frozen=True)
class FPTDecision:

    setup: FPTSetup

    result: PlanResult

    account: StrategyAccountView | None = None

class FPTStrategy:

    def __init__(
        self,
        config: FPTConfig = FPT_UPDATED,
        bracket_policy: BracketConfig = BRACKET_FIXED,
        *,
        record_decisions: bool = False,
        setup_filter: SetupFilter = SetupFilter(),
        reversion_stop_ticks: int | None = None
    ):

        if not isinstance(config, FPTConfig):
            raise TypeError("Expected FPTConfig")

        if not isinstance(
            bracket_policy,
            BracketConfig
        ):
            raise TypeError("Expected BracketConfig")

        self.config = config

        self.bracket_policy = bracket_policy

        self.feedback = []

        self.setup_counts = Counter()

        self.plan_rejections = Counter()

        if type(record_decisions) is not bool:
            raise TypeError(
                "record_decisions must be boolean"
            )

        self.record_decisions = record_decisions

        self.decisions: list[FPTDecision] = []

        self.window = None

        if not isinstance(setup_filter, SetupFilter):

            raise TypeError("Invalid setup filter")

        if reversion_stop_ticks is not None:

            if (
                type(reversion_stop_ticks) is not int

                or reversion_stop_ticks < 1
            ):

                raise ValueError(
                    "Invalid reversion stop distance"
                )

        self.setup_filter = setup_filter

        self.reversion_stop_ticks = reversion_stop_ticks

        self.selection_rejections = Counter()

    def on_window_start(self, window):

        self.window = window

    def on_bar(self, snapshot, account=None):

        setup = detect_setup(
            snapshot,
            self.config
        )

        if setup is None:
            return None

        rejection = self.setup_filter.rejection(setup)

        if rejection is not None:

            self.selection_rejections[rejection] += 1

            return None

        self.setup_counts[setup.kind.value] += 1

        effective_config = self.config

        if (
            setup.regime is MarketRegime.REVERSION

            and self.reversion_stop_ticks is not None
        ):

            effective_config = replace(
                self.config,

                stop_distance_ticks=(
                    self.reversion_stop_ticks
                )
            )

        result = plan_bracket(
            setup,

            effective_config,

            self.bracket_policy
        )

        if self.record_decisions:

            self.decisions.append(
                FPTDecision(
                    setup=setup,

                    result=result,

                    account=account
                )
            )

        if not result.accepted:

            self.plan_rejections[
                result.rejection.value
            ] += 1

            return None

        return intent_from_plan(result.plan)
    
    def on_execution(self, feedback):

        self.feedback.append(feedback)

    def on_window_end(self, window):

        pass

