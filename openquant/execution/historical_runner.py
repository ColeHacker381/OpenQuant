from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

from ..simulation.enums import AccountStatus
from .orders import TradeRequest, EntryRejection

from ..simulation.events import (
    SessionStarted,
    SessionEnded,
    StageActivationRequested,
    PayoutRequested
)

from ..simulation.trading import (
    TradingRequest,
    PositionExposure
)

from ..simulation.policies import (
    StageRiskPolicies,
    StageSessionPolicies,
    MaximumPayoutPolicy
)

from .config import ExecutionConfig

from .orders import TradeRequest

from .sizing import (
    RiskMode,
    SizingResult,
    size_position,
    contract_limit_for
)

from .replay import (
    ReplaySettings,
    ReplayStatus,
    replay_trade,
    ceil_second
)

from .equity_path import (
    ExtremaOrder,
    build_trade_equity_trace
)

from .account_bridge import (
    AccountReplayResult,
    apply_trade_equity_trace
)

from .opportunities import (
    HistoricalOpportunity,
    HistoricalTradingDay
)


class HistoricalRunError(ValueError):
    pass


class OpportunityStatus(str, Enum):

    EXECUTED = "executed"

    ACCOUNT_INACTIVE = "account_inactive"

    SESSION_LOCKED = "session_locked"

    SESSION_POLICY = "session_policy"

    POSITION_BUSY = "position_busy"

    INSUFFICIENT_RISK = "insufficient_risk"

    AUTHORIZATION_REJECTED = "authorization_rejected"

    NO_ENTRY = "no_entry"

    ENTRY_TIMEOUT = "entry_timeout"

    CANCELLED = "cancelled"

    ENTRY_REJECTED = "entry_rejected"


@dataclass(frozen=True)
class OpportunityResult:

    opportunity: HistoricalOpportunity

    status: OpportunityStatus

    sizing: SizingResult | None = None

    execution: AccountReplayResult | None = None

    entry_rejection: EntryRejection | None = None

    @property
    def planned_reward_risk(self):

        from fractions import Fraction

        return Fraction(
            self.opportunity.target_distance_ticks,
            self.opportunity.stop_distance_ticks
        )

    @property
    def executed_reward_risk(self):

        if self.execution is None:
            return None

        trade = self.execution.settled_trade

        if trade is None:
            return None

        return trade.position.reward_risk

    @property
    def net_pnl_cents(self):

        if self.execution is None:
            return None

        return self.execution.realized_pnl_cents


@dataclass(frozen=True)
class HistoricalDayResult:

    trading_date: object

    opportunities: tuple[OpportunityResult, ...]

    stage_before: str
    stage_after: str

    status_after: str

    balance_cents: int
    net_cash_cents: int

    payout_revenue_cents: int

    session_completed: bool

    @property
    def executed_count(self):

        return sum(
            result.status is OpportunityStatus.EXECUTED
            for result in self.opportunities
        )

    @property
    def trading_pnl_cents(self):

        return sum(
            result.net_pnl_cents
            for result in self.opportunities
            if result.net_pnl_cents is not None
        )


@dataclass(frozen=True)
class HistoricalRunResult:

    days: tuple[HistoricalDayResult, ...]

    @property
    def executed_count(self):

        return sum(
            day.executed_count
            for day in self.days
        )

    @property
    def trading_pnl_cents(self):

        return sum(
            day.trading_pnl_cents
            for day in self.days
        )

    @property
    def opportunity_count(self):

        return sum(
            len(day.opportunities)
            for day in self.days
        )

@dataclass(frozen=True)
class HistoricalLifecycleRunner:

    execution_config: ExecutionConfig

    risk_policies: StageRiskPolicies

    session_policies: StageSessionPolicies = field(
        default_factory=StageSessionPolicies
    )

    payout_policy: object = field(
        default_factory=MaximumPayoutPolicy
    )

    replay_settings: ReplaySettings = field(
        default_factory=ReplaySettings
    )

    extrema_order: ExtremaOrder = (
        ExtremaOrder.FAVORABLE_FIRST
    )

    risk_mode: RiskMode = RiskMode.ALL_IN

    reserve_cents: int = 1

    auto_activate: bool = True

    def __post_init__(self):

        from ..market.instruments import require_integer

        require_integer(
            self.reserve_cents,
            "Reserve",
            0
        )

        if not isinstance(self.risk_mode, RiskMode):

            raise TypeError("Invalid risk mode")

        if not isinstance(self.extrema_order, ExtremaOrder):

            raise TypeError("Invalid extrema order")

        if type(self.auto_activate) is not bool:

            raise TypeError("Invalid activation flag")


    def _size(self, account, opportunity):

        policy = self.risk_policies.for_stage(
            account.stage
        )

        risk_budget = policy.risk_cents(account)

        contract_limit = contract_limit_for(
            self.execution_config,
            account.stage_rules.trading
        )

        distance = account.effective_loss_distance_cents

        return size_position(
            self.execution_config,

            stop_distance_ticks=(
                opportunity.stop_distance_ticks
            ),

            risk_budget_cents=risk_budget,

            risk_mode=self.risk_mode,

            max_contracts=contract_limit,

            loss_distance_cents=(
                max(0, distance)
                if distance is not None
                else None
            ),

            reserve_cents=self.reserve_cents
        )

    def _authorize(
        self,
        lifecycle,
        opportunity,
        quantity
    ):

        symbol = (
            self.execution_config
            .execution_instrument.symbol
        )

        if symbol == "MNQ":

            exposure = PositionExposure(
                micro_contracts=quantity
            )

        elif symbol == "NQ":

            exposure = PositionExposure(
                mini_contracts=quantity
            )

        else:

            raise HistoricalRunError(
                f"Unsupported instrument: {symbol}"
            )

        request = TradingRequest(
            current=PositionExposure(),

            proposed=exposure,

            during_news=opportunity.during_news,

            requires_overnight=False,

            requires_weekend=False
        )

        return lifecycle.authorize_trade(request)

    def _execute(
        self,
        lifecycle,
        day,
        opportunity,
        sizing
    ):

        if opportunity.anchored_target is not None:

            raise HistoricalRunError(
                "Anchored account execution requires "
                "CausalLifecycleRunner"
            )

        request = TradeRequest(
            submitted_at=opportunity.submitted_at,

            market_symbol=day.market_symbol,

            direction=opportunity.direction,

            quantity=sizing.quantity,

            stop_distance_ticks=(
                opportunity.stop_distance_ticks
            ),

            target_distance_ticks=(
                opportunity.target_distance_ticks
            )
        )

        replay = replay_trade(
            request=request,

            config=self.execution_config,

            candles=day.candles,

            exit_deadline=opportunity.exit_deadline,

            settings=self.replay_settings
        )

        if replay.status in (
            ReplayStatus.NO_ENTRY,
            ReplayStatus.ENTRY_TIMEOUT
        ):

            status = (
                OpportunityStatus.NO_ENTRY

                if replay.status is ReplayStatus.NO_ENTRY

                else OpportunityStatus.ENTRY_TIMEOUT
            )

            # A submitted order may remain outstanding
            # while waiting for an eligible candle.
            #
            # Do not immediately free the account using
            # retrospective knowledge that no fill occurs.

            delay = (
                self.replay_settings
                .maximum_entry_delay_seconds
            )

            busy_until = opportunity.exit_deadline

            if delay is not None:

                busy_until = min(
                    busy_until,

                    ceil_second(
                        opportunity.submitted_at
                    ) + timedelta(seconds=delay + 1)
                )

            return (
                OpportunityResult(
                    opportunity=opportunity,
                    status=status,
                    sizing=sizing
                ),

                busy_until
            )

        if not replay.closed:

            raise HistoricalRunError(
                "Unresolved historical execution: "
                f"{day.trading_date} | "
                f"{opportunity.submitted_at} | "
                f"{replay.status.value}"
            )

        trace = build_trade_equity_trace(
            request,

            self.execution_config,

            day.candles,

            exit_deadline=opportunity.exit_deadline,

            settings=self.replay_settings,

            extrema_order=self.extrema_order
        )

        execution = apply_trade_equity_trace(
            lifecycle,
            trace
        )

        if not execution.financially_settled:

            raise HistoricalRunError(
                "Historical account settlement incomplete: "
                f"{day.trading_date} | "
                f"{opportunity.submitted_at}"
            )

        return (
            OpportunityResult(
                opportunity=opportunity,

                status=OpportunityStatus.EXECUTED,

                sizing=sizing,

                execution=execution
            ),

            execution.settled_trade.exit.available_at
        )

    def _run_opportunities(
        self,
        lifecycle,
        day
    ):

        results = []

        busy_until = day.start

        for opportunity in day.opportunities:

            if opportunity.submitted_at < busy_until:

                results.append(
                    OpportunityResult(
                        opportunity,
                        OpportunityStatus.POSITION_BUSY
                    )
                )

                continue

            account = lifecycle.account

            if not account.is_active:

                results.append(
                    OpportunityResult(
                        opportunity,
                        OpportunityStatus.ACCOUNT_INACTIVE
                    )
                )

                continue

            # Advance calendar/billing time before
            # assessing the current opportunity.

            lifecycle.advance_time(
                opportunity.submitted_at
            )

            account = lifecycle.account

            if not account.is_active:

                results.append(
                    OpportunityResult(
                        opportunity,
                        OpportunityStatus.ACCOUNT_INACTIVE
                    )
                )

                continue

            if account.session_locked:

                results.append(
                    OpportunityResult(
                        opportunity,
                        OpportunityStatus.SESSION_LOCKED
                    )
                )

                continue

            policy = self.session_policies.for_stage(
                account.stage
            )

            if policy.stop_reason(account) is not None:

                results.append(
                    OpportunityResult(
                        opportunity,
                        OpportunityStatus.SESSION_POLICY
                    )
                )

                continue

            sizing = self._size(
                account,
                opportunity
            )

            if not sizing.can_trade:

                results.append(
                    OpportunityResult(
                        opportunity,

                        OpportunityStatus.INSUFFICIENT_RISK,

                        sizing=sizing
                    )
                )

                continue

            authorization = self._authorize(
                lifecycle,

                opportunity,

                sizing.quantity
            )

            if not authorization.allowed:

                results.append(
                    OpportunityResult(
                        opportunity,

                        OpportunityStatus.AUTHORIZATION_REJECTED,

                        sizing=sizing
                    )
                )

                continue

            result, busy_until = self._execute(
                lifecycle,

                day,

                opportunity,

                sizing
            )

            results.append(result)

        return tuple(results)

    def _request_payout(
        self,
        lifecycle,
        timestamp
    ):

        account = lifecycle.account

        if not account.is_active:
            return

        if account.stage.value not in (
            "funded",
            "live"
        ):
            return

        amount = self.payout_policy.withdrawal_cents(
            lifecycle,
            timestamp
        )

        if type(amount) is not int or amount < 0:

            raise HistoricalRunError(
                "Invalid payout policy amount"
            )

        if amount == 0:
            return

        accepted = lifecycle.process(
            PayoutRequested(
                timestamp=timestamp,

                amount_cents=amount,

                positions_flat=True
            )
        )

        if not accepted:

            raise HistoricalRunError(
                "Requested payout could not be processed"
            )

    def _run_day(
        self,
        lifecycle,
        day
    ):

        stage_before = lifecycle.account.stage.value

        accepted = lifecycle.process(
            SessionStarted(
                timestamp=day.start,

                session_id=day.trading_date.isoformat()
            )
        )

        if accepted:

            results = self._run_opportunities(
                lifecycle,
                day
            )

        else:

            results = tuple(
                OpportunityResult(
                    opportunity,
                    OpportunityStatus.ACCOUNT_INACTIVE
                )

                for opportunity in day.opportunities
            )

        account = lifecycle.account

        if (
            account.terminal_liquidation_pending

            or account.unrealized_pnl_cents != 0
        ):

            raise HistoricalRunError(
                "Cannot complete an unsettled trading day"
            )

        session_completed = False

        if (
            account.is_active

            and account.has_active_session
        ):

            session_completed = lifecycle.process(
                SessionEnded(
                    timestamp=day.end,

                    session_id=day.trading_date.isoformat(),

                    positions_flat=True
                )
            )

            if session_completed:

                self._request_payout(
                    lifecycle,
                    day.end
                )

        account = lifecycle.account

        return HistoricalDayResult(
            trading_date=day.trading_date,

            opportunities=results,

            stage_before=stage_before,

            stage_after=account.stage.value,

            status_after=account.status.value,

            balance_cents=account.balance_cents,

            net_cash_cents=account.net_cash_flow_cents,

            payout_revenue_cents=(
                account.lifetime_trader_payouts_cents
            ),

            session_completed=session_completed
        )

    def run(
        self,
        lifecycle,
        days
    ) -> HistoricalRunResult:

        results = []

        previous_date = None
        previous_end = None

        account = lifecycle.account

        if account.has_active_session:

            raise HistoricalRunError(
                "Runner requires an account outside "
                "an active session"
            )

        if account.terminal_liquidation_pending:

            raise HistoricalRunError(
                "Unsettled account cannot be replayed"
            )

        if account.unrealized_pnl_cents != 0:

            raise HistoricalRunError(
                "Runner requires a flat account"
            )

        for day in days:

            if not isinstance(day, HistoricalTradingDay):

                raise TypeError(
                    "Expected HistoricalTradingDay"
                )

            if (
                previous_date is not None

                and day.trading_date <= previous_date
            ):

                raise HistoricalRunError(
                    "Trading dates must be chronological"
                )

            if (
                previous_end is not None

                and day.start < previous_end
            ):

                raise HistoricalRunError(
                    "Overlapping trading days"
                )

            account = lifecycle.account

            if (
                account.status
                is AccountStatus.AWAITING_ACTIVATION
            ):

                if not self.auto_activate:
                    break

                lifecycle.process(
                    StageActivationRequested(
                        timestamp=day.start
                    )
                )

            if not lifecycle.account.is_active:

                break

            result = self._run_day(
                lifecycle,
                day
            )

            results.append(result)

            previous_date = day.trading_date

            previous_end = day.end

            if (
                lifecycle.account.status
                is AccountStatus.TERMINATED
            ):

                break

        return HistoricalRunResult(
            days=tuple(results)
        )