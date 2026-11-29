from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol
from datetime import datetime

from .account import AccountState

from .enums import AccountStage

from .lifecycle import AccountLifecycle

from .events import PayoutRequested

class RiskPolicy(Protocol):

    def risk_cents(
        self,
        account: AccountState
    ) -> int:

        ...

@dataclass(frozen=True)
class FixedRiskPolicy:

    amount_cents: int

    def __post_init__(self):

        if (
            type(self.amount_cents) is not int

            or self.amount_cents < 0
        ):

            raise ValueError(
                "Risk must be nonnegative integer cents"
            )

    def risk_cents(
        self,
        account: AccountState
    ) -> int:

        return self.amount_cents

@dataclass(frozen=True)
class DrawdownRelativeRiskPolicy:

    fraction: Fraction

    maximum_risk_cents: int

    minimum_risk_cents: int = 1

    reserve_cents: int = 0

    def __post_init__(self):

        if (
            not isinstance(self.fraction, Fraction)

            or not 0 < self.fraction <= 1
        ):

            raise ValueError(
                "Risk fraction must be in (0, 1]"
            )

        for value in (
            self.maximum_risk_cents,
            self.minimum_risk_cents,
            self.reserve_cents
        ):

            if type(value) is not int or value < 0:

                raise ValueError(
                    "Invalid monetary policy parameter"
                )

        if (
            self.minimum_risk_cents
            > self.maximum_risk_cents
        ):

            raise ValueError(
                "Minimum risk exceeds maximum risk"
            )

    def risk_cents(
        self,
        account: AccountState
    ) -> int:

        distance = (
            account.effective_loss_distance_cents
        )

        if distance is None:

            risk = self.maximum_risk_cents

        else:

            available = max(
                0,
                distance - self.reserve_cents
            )

            risk = (
                available
                * self.fraction.numerator
                // self.fraction.denominator
            )

            risk = min(
                risk,
                self.maximum_risk_cents
            )

        if risk < self.minimum_risk_cents:

            return 0

        return risk

@dataclass(frozen=True)
class StageRiskPolicies:

    evaluation: RiskPolicy

    funded: RiskPolicy

    live: RiskPolicy

    def for_stage(
        self,
        stage: AccountStage
    ) -> RiskPolicy:

        if stage is AccountStage.EVALUATION:

            return self.evaluation

        if stage is AccountStage.FUNDED:

            return self.funded

        if stage is AccountStage.LIVE:

            return self.live

        raise ValueError(
            f"Unsupported stage: {stage}"
        )

class PayoutPolicy(Protocol):

    def withdrawal_cents(
        self,
        lifecycle: AccountLifecycle,
        timestamp: datetime
    ) -> int:

        ...

@dataclass(frozen=True)
class MaximumPayoutPolicy:

    def withdrawal_cents(
        self,
        lifecycle: AccountLifecycle,
        timestamp: datetime
    ) -> int:

        rules = lifecycle.engine.payout

        if rules is None:

            return 0

        probe = PayoutRequested(
            timestamp=timestamp,

            amount_cents=(
                rules.minimum_amount_cents
            ),

            positions_flat=True
        )

        decision = lifecycle.assess_payout(
            probe
        )

        if not decision.allowed:

            return 0

        return decision.maximum_withdrawal_cents


@dataclass(frozen=True)
class BufferPayoutPolicy:

    reserve_cents: int

    def __post_init__(self):

        if (
            type(self.reserve_cents) is not int

            or self.reserve_cents < 0
        ):

            raise ValueError(
                "Invalid payout reserve"
            )

    def withdrawal_cents(
        self,
        lifecycle: AccountLifecycle,
        timestamp: datetime
    ) -> int:

        maximum = MaximumPayoutPolicy()

        capacity = maximum.withdrawal_cents(
            lifecycle,
            timestamp
        )

        if capacity == 0:

            return 0

        account = lifecycle.account

        distance = account.remaining_drawdown_cents

        if distance is None:

            amount = capacity

        else:

            available = max(
                0,
                distance - self.reserve_cents
            )

            amount = min(
                capacity,
                available
            )

        minimum = (
            lifecycle.engine.payout.minimum_amount_cents
        )

        if amount < minimum:

            return 0

        return amount

@dataclass(frozen=True)
class NoPayoutPolicy:

    def withdrawal_cents(
        self,
        lifecycle: AccountLifecycle,
        timestamp: datetime
    ) -> int:

        return 0

@dataclass(frozen=True)
class ResetPolicy:

    maximum_resets: int = 0

    def __post_init__(self):

        if (
            type(self.maximum_resets) is not int

            or self.maximum_resets < 0
        ):

            raise ValueError(
                "Invalid maximum reset count"
            )

    def should_reset(
        self,
        lifecycle: AccountLifecycle
    ) -> bool:

        from .enums import (
            AccountStatus,
            EvaluationOutcome
        )

        account = lifecycle.account

        return (
            account.stage
            is AccountStage.EVALUATION

            and account.status
            is AccountStatus.TERMINATED

            and account.evaluation_outcome
            is EvaluationOutcome.FAILED

            and lifecycle.fees.reset_cents is not None

            and account.reset_count
            < self.maximum_resets
        )

@dataclass(frozen=True)
class ActivationPolicy:

    enabled: bool = True

    def __post_init__(self):

        if type(self.enabled) is not bool:

            raise TypeError(
                "Activation enabled must be boolean"
            )

    def should_activate(
        self,
        lifecycle: AccountLifecycle
    ) -> bool:

        from .enums import AccountStatus

        return (
            self.enabled

            and lifecycle.account.status
            is AccountStatus.AWAITING_ACTIVATION
        )

