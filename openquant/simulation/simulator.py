from dataclasses import dataclass, field

from .policies import (
    StageSessionPolicies,
    SessionStopReason
)

from datetime import (
    datetime,
    timedelta,
    timezone
)

from enum import Enum

from ..propfirm.revision import FirmRevision

from ..propfirm.validation import SimulationMode

from .enums import (
    AccountStage,
    AccountStatus
)

from .events import (
    SessionStarted,
    SessionEnded,
    EquityUpdated,
    TradeRealized,
    PayoutRequested
)

from .lifecycle import (
    AccountLifecycle,
    LifecycleResult,
    normalize_timestamp
)

from .outcomes import (
    OutcomeSource,
    TradeOpportunity,
    scale_return
)

from .policies import (
    StageRiskPolicies,
    PayoutPolicy,
    MaximumPayoutPolicy,
    ResetPolicy,
    ActivationPolicy
)

from .trading import (
    PositionExposure,
    TradingRequest
)

@dataclass(frozen=True)
class SimulationConfig:

    start: datetime

    maximum_sessions: int = 90

    commission_cents: int = 500

    mode: SimulationMode = (
        SimulationMode.FULL_LIFECYCLE
    )

    require_verified: bool = True

    strict: bool = True

    def __post_init__(self):

        object.__setattr__(
            self,
            "start",
            normalize_timestamp(self.start)
        )

        if (
            type(self.maximum_sessions) is not int

            or self.maximum_sessions <= 0
        ):

            raise ValueError(
                "Maximum sessions must be positive"
            )

        if (
            type(self.commission_cents) is not int

            or self.commission_cents < 0
        ):

            raise ValueError(
                "Commission must be nonnegative"
            )

        if not isinstance(
            self.mode,
            SimulationMode
        ):

            raise TypeError(
                "Invalid simulation mode"
            )

        for name in (
            "require_verified",
            "strict"
        ):

            if type(getattr(self, name)) is not bool:

                raise TypeError(
                    f"{name} must be boolean"
                )

class SimulationStopReason(str, Enum):

    HORIZON_REACHED = "horizon_reached"

    SOURCE_EXHAUSTED = "source_exhausted"

    ACCOUNT_STOPPED = "account_stopped"

@dataclass(frozen=True)
class SimulationResult:

    seed: int

    lifecycle: LifecycleResult

    stop_reason: SimulationStopReason

    sessions_consumed: int

    opportunities_inspected: int

    opportunities_executed: int

    authorization_rejections: int

    risk_policy_skips: int

    first_payout_at: datetime | None

    first_payout_elapsed_days: float | None

    session_policy_skips: int = 0

    sessions_stopped_by_trade_limit: int = 0

    sessions_stopped_by_profit_target: int = 0

    sessions_stopped_by_loss_limit: int = 0

    funded_activated_at: datetime | None = None

    days_to_funding: float | None = None

    acquisition_expenses_cents: int | None = None

    opportunities_available: int = 0

    @property
    def net_cash_cents(self) -> int:

        return self.lifecycle.net_cash_cents

    @property
    def profitable(self) -> bool:

        return self.lifecycle.profitable

@dataclass
class SimulationCounters:

    sessions_consumed: int = 0

    opportunities_inspected: int = 0

    opportunities_executed: int = 0

    authorization_rejections: int = 0

    risk_policy_skips: int = 0

    session_policy_skips: int = 0

    sessions_stopped_by_trade_limit: int = 0

    sessions_stopped_by_profit_target: int = 0

    sessions_stopped_by_loss_limit: int = 0

    opportunities_available: int = 0

def session_timestamps(
    start: datetime,
    count: int
):

    current = normalize_timestamp(start)

    generated = 0

    while generated < count:

        if current.weekday() < 5:

            yield current

            generated += 1

        current += timedelta(days=1)

@dataclass(frozen=True)
class AccountSimulator:

    revision: FirmRevision

    source: OutcomeSource

    risk_policies: StageRiskPolicies

    config: SimulationConfig

    payout_policy: PayoutPolicy = field(
        default_factory=MaximumPayoutPolicy
    )

    reset_policy: ResetPolicy = field(
        default_factory=ResetPolicy
    )

    activation_policy: ActivationPolicy = field(
        default_factory=ActivationPolicy
    )

    session_policies: StageSessionPolicies = field(
        default_factory=StageSessionPolicies
    )

    def _can_continue(
        self,
        lifecycle: AccountLifecycle
    ) -> bool:

        if lifecycle.account.is_active:

            return True

        if self.activation_policy.should_activate(
            lifecycle
        ):

            return True

        if self.reset_policy.should_reset(
            lifecycle
        ):

            return True

        return False

    def _prepare_session(
        self,
        lifecycle: AccountLifecycle,
        timestamp: datetime
    ) -> bool:

        if lifecycle.account.is_active:

            return True

        if self.activation_policy.should_activate(
            lifecycle
        ):

            lifecycle.activate(timestamp)

            return True

        if self.reset_policy.should_reset(
            lifecycle
        ):

            lifecycle.reset(timestamp)

            return True

        return False

    def _execute_opportunity(
        self,
        lifecycle: AccountLifecycle,

        opportunity: TradeOpportunity,

        timestamp: datetime,

        duration: timedelta,

        counters: SimulationCounters
    ) -> None:

        account = lifecycle.account

        counters.opportunities_inspected += 1

        policy = self.risk_policies.for_stage(
            account.stage
        )

        risk = policy.risk_cents(account)

        if type(risk) is not int or risk < 0:

            raise ValueError(
                "Risk policy returned invalid risk"
            )

        if risk == 0:

            counters.risk_policy_skips += 1

            return

        request = (
            _NEWS_TRADE_REQUEST

            if opportunity.during_news

            else _NORMAL_TRADE_REQUEST
        )

        decision = lifecycle.authorize_trade(
            request
        )

        if not decision.allowed:

            counters.authorization_rejections += 1

            return

        counters.opportunities_executed += 1

        # Apply the supplied intermediate
        # unrealized PnL observations.

        path = opportunity.intratrade_path_r

        for index, mark in enumerate(
            path,
            start=1
        ):

            mark_time = (
                timestamp

                + duration
                * (index / (len(path) + 1))
            )

            processed = lifecycle.process(
                EquityUpdated(
                    mark_time,

                    scale_return(
                        risk,
                        mark
                    )
                )
            )

            if (
                not processed
                or not lifecycle.account.is_active
            ):

                return

        # The trade has reached its supplied exit.

        gross_pnl = scale_return(
            risk,
            opportunity.return_r
        )

        lifecycle.process(
            TradeRealized(
                timestamp + duration,

                gross_pnl_cents=gross_pnl,

                commission_cents=(
                    self.config.commission_cents
                ),

                remaining_unrealized_pnl_cents=0
            )
        )

    def _request_payout(
        self,
        lifecycle: AccountLifecycle,
        timestamp: datetime
    ) -> None:

        account = lifecycle.account

        if not account.is_active:

            return

        if account.stage not in (
            AccountStage.FUNDED,
            AccountStage.LIVE
        ):

            return

        amount = (
            self.payout_policy.withdrawal_cents(
                lifecycle,
                timestamp
            )
        )

        if type(amount) is not int or amount < 0:

            raise ValueError(
                "Payout policy returned invalid amount"
            )

        if amount == 0:

            return

        request = PayoutRequested(
            timestamp=timestamp,

            amount_cents=amount,

            positions_flat=True
        )

        decision = lifecycle.assess_payout(
            request
        )

        if not decision.allowed:

            raise RuntimeError(
                "Payout policy requested "
                "an ineligible withdrawal"
            )

        lifecycle.process(request)

    def _run_session(
        self,
        lifecycle: AccountLifecycle,

        opportunities: tuple[
            TradeOpportunity, ...
        ],

        timestamp: datetime,

        counters: SimulationCounters
    ) -> None:

        counters.opportunities_available += len(opportunities)
        session_id = timestamp.date().isoformat()

        processed = lifecycle.process(
            SessionStarted(
                timestamp,
                session_id
            )
        )

        if (
            not processed
            or not lifecycle.account.is_active
        ):

            return

        session_duration = timedelta(hours=6)

        # Divide the session into evenly
        # spaced synthetic trading slots.

        slot = (
            session_duration
            / (len(opportunities) + 1)
        )

        session_policy = self.session_policies.for_stage(
            lifecycle.account.stage
        )

        for index, opportunity in enumerate(
            opportunities
        ):

            account = lifecycle.account

            if not account.is_active:

                break

            reason = session_policy.stop_reason(
                account
            )

            if reason is not None:

                counters.session_policy_skips += (
                    len(opportunities) - index
                )

                if reason is SessionStopReason.TRADE_LIMIT:

                    counters.sessions_stopped_by_trade_limit += 1

                elif reason is SessionStopReason.PROFIT_TARGET:

                    counters.sessions_stopped_by_profit_target += 1

                elif reason is SessionStopReason.LOSS_LIMIT:

                    counters.sessions_stopped_by_loss_limit += 1

                break

            trade_start = timestamp + slot * index

            self._execute_opportunity(
                lifecycle,

                opportunity,

                trade_start,

                slot,

                counters
            )

        if not lifecycle.account.is_active:

            return

        session_end = (
            timestamp + session_duration
        )

        processed = lifecycle.process(
            SessionEnded(
                session_end,

                session_id,

                positions_flat=True
            )
        )

        if processed:

            self._request_payout(
                lifecycle,
                session_end
            )

    def run(
        self,
        seed: int = 42,
        *,
        account_id: str = "simulation_account"
    ) -> SimulationResult:

        if type(seed) is not int:

            raise TypeError(
                "Seed must be an integer"
            )

        lifecycle = AccountLifecycle.purchase(
            account_id=account_id,

            revision=self.revision,

            timestamp=self.config.start,

            mode=self.config.mode,

            require_verified=(
                self.config.require_verified
            ),

            strict=self.config.strict
        )

        funded_activated_at = None

        acquisition_expenses_cents = None

        if lifecycle.account.stage is AccountStage.FUNDED:

            funded_activated_at = lifecycle.clock

            acquisition_expenses_cents = (
                lifecycle.account.total_cash_expenses_cents
            )

        elif lifecycle.account.stage is AccountStage.LIVE:

            acquisition_expenses_cents = 0

        counters = SimulationCounters()

        source = iter(
            self.source.sessions(seed)
        )

        stop_reason = (
            SimulationStopReason.HORIZON_REACHED
        )

        for timestamp in session_timestamps(
            self.config.start,

            self.config.maximum_sessions
        ):

            if not self._can_continue(lifecycle):

                stop_reason = (
                    SimulationStopReason.ACCOUNT_STOPPED
                )

                break

            # Do not purchase a reset or activate
            # a new stage if no market data remains.

            try:

                opportunities = next(source)

            except StopIteration:

                stop_reason = (
                    SimulationStopReason.SOURCE_EXHAUSTED
                )

                break

            if not self._prepare_session(
                lifecycle,
                timestamp
            ):

                stop_reason = (
                    SimulationStopReason.ACCOUNT_STOPPED
                )

                break

            counters.sessions_consumed += 1

            if (
                lifecycle.account.stage is AccountStage.FUNDED
                and funded_activated_at is None
            ):

                funded_activated_at = lifecycle.clock

                acquisition_expenses_cents = (
                    lifecycle.account.total_cash_expenses_cents
                )

            self._run_session(
                lifecycle,

                opportunities,

                timestamp,

                counters
            )

        # Terminal outcomes take precedence over
        # reaching the horizon at the same time.

        if not self._can_continue(lifecycle):

            stop_reason = (
                SimulationStopReason.ACCOUNT_STOPPED
            )

        account = lifecycle.account

        first_payout_at = None

        first_payout_elapsed_days = None

        for record in account.payout_history:

            if record.trader_amount_cents > 0:

                first_payout_at = record.timestamp

                elapsed = (
                    first_payout_at
                    - account.purchased_at
                )

                first_payout_elapsed_days = (
                    elapsed.total_seconds()
                    / 86_400
                )

                break

        if acquisition_expenses_cents is None:

            acquisition_expenses_cents = (
                lifecycle.account.total_cash_expenses_cents
            )

        days_to_funding = (
            (
                funded_activated_at
                - lifecycle.account.purchased_at
            ).total_seconds() / 86_400

            if funded_activated_at is not None

            else None
)

        return SimulationResult(
            seed=seed,

            lifecycle=lifecycle.result(),

            stop_reason=stop_reason,

            sessions_consumed=(
                counters.sessions_consumed
            ),

            opportunities_inspected=(
                counters.opportunities_inspected
            ),

            opportunities_executed=(
                counters.opportunities_executed
            ),

            authorization_rejections=(
                counters.authorization_rejections
            ),

            risk_policy_skips=(
                counters.risk_policy_skips
            ),

            first_payout_at=first_payout_at,

            first_payout_elapsed_days=(
                first_payout_elapsed_days
            ),

            session_policy_skips=(
                counters.session_policy_skips
            ),

            sessions_stopped_by_trade_limit=(
                counters.sessions_stopped_by_trade_limit
            ),

            sessions_stopped_by_profit_target=(
                counters.sessions_stopped_by_profit_target
            ),

            sessions_stopped_by_loss_limit=(
                counters.sessions_stopped_by_loss_limit
            ),

            funded_activated_at=funded_activated_at,

            days_to_funding=days_to_funding,

            acquisition_expenses_cents=acquisition_expenses_cents,

            opportunities_available=(
                counters.opportunities_available
            )
        )


_STANDARD_EXPOSURE = PositionExposure()

_SINGLE_MICRO_EXPOSURE = PositionExposure(
    micro_contracts=1
)


_NORMAL_TRADE_REQUEST = TradingRequest(
    current=_STANDARD_EXPOSURE,

    proposed=_SINGLE_MICRO_EXPOSURE,

    during_news=False,

    requires_overnight=False,

    requires_weekend=False
)


_NEWS_TRADE_REQUEST = TradingRequest(
    current=_STANDARD_EXPOSURE,

    proposed=_SINGLE_MICRO_EXPOSURE,

    during_news=True,

    requires_overnight=False,

    requires_weekend=False
)