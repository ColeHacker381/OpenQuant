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

from enum import Enum


class SessionStopReason(str, Enum):

    TRADE_LIMIT = "trade_limit"

    PROFIT_TARGET = "profit_target"

    LOSS_LIMIT = "loss_limit"


@dataclass(frozen=True)
class SessionTradingPolicy:

    maximum_trades: int | None = None

    profit_target_cents: int | None = None

    loss_limit_cents: int | None = None

    def __post_init__(self):

        for name in (
            "maximum_trades",
            "profit_target_cents",
            "loss_limit_cents"
        ):

            value = getattr(self, name)

            if value is None:
                continue

            if type(value) is not int or value <= 0:

                raise ValueError(
                    f"{name} must be a positive integer"
                )

    def stop_reason(
        self,
        account: AccountState
    ) -> SessionStopReason | None:

        if (
            self.maximum_trades is not None

            and account.session_trade_count
            >= self.maximum_trades
        ):

            return SessionStopReason.TRADE_LIMIT

        pnl = account.session_realized_pnl_cents

        if (
            self.profit_target_cents is not None

            and pnl >= self.profit_target_cents
        ):

            return SessionStopReason.PROFIT_TARGET

        if (
            self.loss_limit_cents is not None

            and pnl <= -self.loss_limit_cents
        ):

            return SessionStopReason.LOSS_LIMIT

        return None

    def allows_trade(
        self,
        account: AccountState
    ) -> bool:

        return self.stop_reason(account) is None

@dataclass(frozen=True)
class StageSessionPolicies:

    evaluation: SessionTradingPolicy = SessionTradingPolicy()

    funded: SessionTradingPolicy = SessionTradingPolicy()

    live: SessionTradingPolicy = SessionTradingPolicy()

    def for_stage(
        self,
        stage: AccountStage
    ) -> SessionTradingPolicy:

        if stage is AccountStage.EVALUATION:

            return self.evaluation

        if stage is AccountStage.FUNDED:

            return self.funded

        if stage is AccountStage.LIVE:

            return self.live

        raise ValueError(
            f"Unsupported stage: {stage}"
        )