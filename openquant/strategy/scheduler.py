from bisect import bisect_right
from dataclasses import dataclass
from datetime import timedelta
from typing import Callable

from ..market import (
    BarInterval,
    SessionWindow
)

from ..market.instruments import require_integer

from ..market.windows import (
    WindowHistory,
    resolve_schedule,
    window_within_schedule,
    extract_window_history
)

from ..execution import (
    HistoricalTradingDay,
    HistoricalOpportunity,
    HistoricalLifecycleRunner,
    HistoricalRunError,
    OpportunityResult,
    OpportunityStatus,
    IncrementalExecution,
    IncrementalStatus,
    TradeRequest
)

from .base import SignalIntent

from .feedback import (
    StatefulStrategy,
    StrategyAccountView,
    ExecutionFeedback
)

from .snapshot import iter_market_snapshots


@dataclass(frozen=True)
class CausalTradingDay(HistoricalTradingDay):

    windows: tuple[WindowHistory, ...] = ()

    def __post_init__(self):

        super().__post_init__()

        if self.opportunities:

            raise ValueError(
                "Causal trading days must not contain "
                "pre-generated opportunities"
            )

        object.__setattr__(
            self,
            "windows",
            tuple(self.windows)
        )

        previous_end = None
        names = set()

        for history in self.windows:

            if not isinstance(history, WindowHistory):

                raise TypeError("Invalid window history")

            window = history.window

            if window.trading_date != self.trading_date:

                raise ValueError(
                    "Window trading date mismatch"
                )

            if history.market_symbol != self.market_symbol:

                raise ValueError(
                    "Window contract mismatch"
                )

            if not (
                self.start <= window.start
                < window.end <= self.end
            ):

                raise ValueError(
                    "Window outside accounting day"
                )

            if window.name in names:

                raise ValueError(
                    "Duplicate window name"
                )

            names.add(window.name)

            if (
                previous_end is not None

                and window.start < previous_end
            ):

                raise ValueError(
                    "Overlapping or unordered windows"
                )

            previous_end = window.end

            expected = extract_window_history(
                window,

                self.market_symbol,

                self.candles
            )

            if history.bars != expected.bars:

                raise ValueError(
                    "Window history differs from trading day"
                )

def build_causal_day(
    session,
    specs
) -> CausalTradingDay:

    full = session.history(
        BarInterval.SECOND_1,

        window=SessionWindow.FULL_SESSION
    )

    segments = session.window_segments(
        SessionWindow.FULL_SESSION
    )

    histories = []

    for window in resolve_schedule(
        session.trading_date,
        specs
    ):

        if not window_within_schedule(
            window,
            segments
        ):

            continue

        histories.append(
            extract_window_history(
                window,

                session.symbol,

                full.bars
            )
        )

    return CausalTradingDay(
        trading_date=session.trading_date,

        market_symbol=session.symbol,

        start=session.market_open,

        end=session.market_close,

        candles=full.bars,

        opportunities=(),

        windows=tuple(histories)
    )

@dataclass(frozen=True, kw_only=True)
class CausalLifecycleRunner(HistoricalLifecycleRunner):

    strategy_factory: Callable[[], StatefulStrategy]

    signal_interval: BarInterval = BarInterval.MINUTE_1

    flatten_lead_seconds: int = 0

    def __post_init__(self):

        super().__post_init__()

        if not callable(self.strategy_factory):

            raise TypeError(
                "Strategy factory must be callable"
            )

        if self.signal_interval not in (
            BarInterval.MINUTE_1,
            BarInterval.MINUTE_5,
            BarInterval.MINUTE_15
        ):

            raise ValueError(
                "Unsupported signal interval"
            )

        require_integer(
            self.flatten_lead_seconds,

            "Flatten lead",

            0
        )

    def _account_view(
        self,
        lifecycle,
        timestamp,
        execution
    ) -> StrategyAccountView:

        account = lifecycle.account

        return StrategyAccountView(
            as_of=timestamp,

            stage=account.stage.value,

            status=account.status.value,

            balance_cents=account.balance_cents,

            equity_cents=account.equity_cents,

            remaining_loss_distance_cents=(
                account.effective_loss_distance_cents
            ),

            session_pnl_cents=(
                account.session_realized_pnl_cents
            ),

            session_trade_count=(
                account.session_trade_count
            ),

            session_locked=account.session_locked,

            execution_status=(
                execution.status

                if execution is not None

                else None
            )
        )

    def _submit_signal(
        self,
        lifecycle,
        opportunity,
        market_symbol,
        execution,
        flatten_at
    ):

        account = lifecycle.account

        if execution is not None:

            return (
                OpportunityResult(
                    opportunity,
                    OpportunityStatus.POSITION_BUSY
                ),

                None
            )

        if not account.is_active:

            return (
                OpportunityResult(
                    opportunity,
                    OpportunityStatus.ACCOUNT_INACTIVE
                ),

                None
            )

        if account.session_locked:

            return (
                OpportunityResult(
                    opportunity,
                    OpportunityStatus.SESSION_LOCKED
                ),

                None
            )

        policy = self.session_policies.for_stage(
            account.stage
        )

        if policy.stop_reason(account) is not None:

            return (
                OpportunityResult(
                    opportunity,
                    OpportunityStatus.SESSION_POLICY
                ),

                None
            )

        sizing = self._size(
            account,
            opportunity
        )

        if not sizing.can_trade:

            return (
                OpportunityResult(
                    opportunity,

                    OpportunityStatus.INSUFFICIENT_RISK,

                    sizing=sizing
                ),

                None
            )

        authorization = self._authorize(
            lifecycle,

            opportunity,

            sizing.quantity
        )

        if not authorization.allowed:

            return (
                OpportunityResult(
                    opportunity,

                    OpportunityStatus.AUTHORIZATION_REJECTED,

                    sizing=sizing
                ),

                None
            )

        request = TradeRequest(
            submitted_at=opportunity.submitted_at,

            market_symbol=market_symbol,

            direction=opportunity.direction,

            quantity=sizing.quantity,

            stop_distance_ticks=(
                opportunity.stop_distance_ticks
            ),

            target_distance_ticks=(
                opportunity.target_distance_ticks
            ),

            anchored_target=opportunity.anchored_target
        )

        def validate_entry():

            current = lifecycle.account

            if (
                not current.is_active
                or current.session_locked
            ):
                return False

            current_policy = (
                self.session_policies.for_stage(
                    current.stage
                )
            )

            if (
                current_policy.stop_reason(current)
                is not None
            ):
                return False

            current_sizing = self._size(
                current,
                opportunity
            )

            if (
                not current_sizing.can_trade
                or current_sizing.quantity < request.quantity
            ):
                return False

            return self._authorize(
                lifecycle,
                opportunity,
                request.quantity
            ).allowed

        submitted = IncrementalExecution(
            lifecycle,

            request,

            self.execution_config,

            exit_deadline=opportunity.exit_deadline,

            settings=self.replay_settings,

            extrema_order=self.extrema_order,

            flatten_at=flatten_at,

            entry_validator=(
                validate_entry

                if opportunity.anchored_target is not None

                else None
            )
        )

        # Placeholder until the accepted order
        # has either settled or expired.

        return sizing, submitted

    def _completed_result(
        self,
        opportunity,
        sizing,
        execution
    ) -> OpportunityResult:

        if execution.status in (
            IncrementalStatus.SETTLED,
            IncrementalStatus.LIQUIDATED
        ):

            if (
                execution.result is None

                or not execution.result.financially_settled
            ):

                raise HistoricalRunError(
                    "Completed execution lacks settlement"
                )

            return OpportunityResult(
                opportunity=opportunity,

                status=OpportunityStatus.EXECUTED,

                sizing=sizing,

                execution=execution.result
            )

        statuses = {
            IncrementalStatus.NO_ENTRY:
                OpportunityStatus.NO_ENTRY,

            IncrementalStatus.ENTRY_TIMEOUT:
                OpportunityStatus.ENTRY_TIMEOUT,

            IncrementalStatus.CANCELLED:
                OpportunityStatus.CANCELLED,

            IncrementalStatus.ENTRY_REJECTED:
                OpportunityStatus.ENTRY_REJECTED,
        }

        if execution.status not in statuses:

            raise HistoricalRunError(
                "Execution cannot be finalized: "
                f"{execution.status.value}"
            )

        return OpportunityResult(
            opportunity=opportunity,

            status=statuses[execution.status],

            sizing=sizing,

            entry_rejection=execution.entry_rejection
        )


    def _run_window(
        self,
        lifecycle,
        history
    ):

        window = history.window

        if self.flatten_lead_seconds >= window.expected_seconds:

            raise HistoricalRunError(
                "Flatten lead exceeds strategy window"
            )

        flatten_at = None

        if self.flatten_lead_seconds:

            flatten_at = (
                window.end

                - timedelta(
                    seconds=self.flatten_lead_seconds
                )
            )

        entry_cutoff = (
            flatten_at

            if flatten_at is not None

            else window.end
        )

        lifecycle.advance_time(window.start)

        if not lifecycle.account.is_active:

            return ()

        strategy = self.strategy_factory()

        strategy.on_window_start(window)

        results = []

        execution = None

        pending_opportunity = None
        pending_sizing = None
        pending_index = None

        bars = history.bars

        cursor = 0

        def complete_execution():

            nonlocal execution
            nonlocal pending_opportunity
            nonlocal pending_sizing
            nonlocal pending_index

            if execution is None or not execution.done:

                raise HistoricalRunError(
                    "Execution is not complete"
                )

            result = self._completed_result(
                pending_opportunity,

                pending_sizing,

                execution
            )

            # Replace the placeholder created at
            # submission, preserving signal order.

            results[pending_index] = result

            feedback = ExecutionFeedback(
                submitted_at=(
                    pending_opportunity.submitted_at
                ),

                finished_at=execution.finished_at,

                direction=pending_opportunity.direction,

                status=execution.status,

                trade=execution.trade,

                entry_rejection=execution.entry_rejection
            )

            execution = None

            pending_opportunity = None
            pending_sizing = None
            pending_index = None

            strategy.on_execution(feedback)

        def advance_market(timestamp):

            nonlocal cursor

            # Identify only those observations
            # available through this timestamp.

            limit = bisect_right(
                bars,

                timestamp,

                lo=cursor,

                key=lambda bar: bar.end_timestamp
            )

            while (
                execution is not None

                and cursor < limit
            ):

                execution.on_bar(
                    bars[cursor]
                )

                cursor += 1

                if execution.done:

                    complete_execution()

            # No position is exposed to the
            # remaining bars in this interval.

            cursor = limit

            if execution is not None:

                execution.advance_to(timestamp)

                if execution.done:

                    complete_execution()

        def advance_account(timestamp):

            if not lifecycle.account.is_active:

                return

            lifecycle.advance_time(timestamp)

            if lifecycle.account.is_active:

                return

            if execution is None:

                return

            if execution.pending:

                execution.cancel_pending(timestamp)

                complete_execution()

                return

            raise HistoricalRunError(
                "Account expired while a historical "
                "position remained open"
            )

        for snapshot in iter_market_snapshots(
            history,
            self.signal_interval
        ):

            timestamp = snapshot.as_of

            if timestamp >= entry_cutoff:

                break

            # 1. Process outstanding execution using
            #    all observations available now.

            advance_market(timestamp)

            # 2. Advance calendar and billing state.

            advance_account(timestamp)

            # 3. Stop generating signals after a
            #    terminal account event.

            if not lifecycle.account.is_active:

                break

            # 4. Release immutable current state.

            view = self._account_view(
                lifecycle,

                timestamp,

                execution
            )

            # 5. Strategy decides using information
            #    available through timestamp only.

            intent = strategy.on_bar(
                snapshot,
                view
            )

            if intent is None:

                continue

            if not isinstance(intent, SignalIntent):

                raise TypeError(
                    "Expected SignalIntent or None"
                )

            opportunity = HistoricalOpportunity(
                submitted_at=timestamp,

                exit_deadline=window.end,

                direction=intent.direction,

                stop_distance_ticks=(
                    intent.stop_distance_ticks
                ),

                target_distance_ticks=(
                    intent.target_distance_ticks
                ),

                window=window.name,

                anchored_target=intent.anchored_target,


            )

            # 6. Authorize and submit without
            #    inspecting any future candles.

            result, submitted = self._submit_signal(
                lifecycle,

                opportunity,

                history.market_symbol,

                execution,

                flatten_at
            )

            if submitted is None:

                results.append(result)

                continue

            pending_index = len(results)

            pending_opportunity = opportunity

            pending_sizing = result

            results.append(None)

            execution = submitted

        # Complete any outstanding order or
        # position before leaving the window.

        if execution is not None:

            advance_market(window.end)

        if execution is not None:

            raise HistoricalRunError(
                "Execution remained unresolved at "
                "strategy window end"
            )

        if lifecycle.account.is_active:

            lifecycle.advance_time(window.end)

        strategy.on_window_end(window)

        if any(result is None for result in results):

            raise HistoricalRunError(
                "Unresolved opportunity result"
            )

        return tuple(results)

    def _run_opportunities(
        self,
        lifecycle,
        day
    ):

        if not isinstance(day, CausalTradingDay):

            raise TypeError(
                "Causal runner requires CausalTradingDay"
            )

        results = []

        for history in day.windows:

            if not lifecycle.account.is_active:

                break

            results.extend(
                self._run_window(
                    lifecycle,
                    history
                )
            )

        return tuple(results)