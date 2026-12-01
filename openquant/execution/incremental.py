from datetime import timedelta
from enum import Enum
from .orders import TradeRequest, EntryRejection

from ..market.models import normalize_timestamp

from ..simulation.events import EquityUpdated

from .config import ExecutionConfig

from .orders import TradeRequest

from .positions import Position, ClosedTrade

from .enums import (
    FillReason,
    IntrabarPolicy
)

from .fills import create_fill

from .replay import (
    ReplaySettings,
    ceil_second,
    evaluate_exit,
    validate_candles
)

from .equity_path import (
    ExtremaOrder,
    create_equity_mark,
    ordered_extrema
)

from .liquidation import create_liquidation_trade

from .account_bridge import (
    AccountReplayStatus,
    AccountReplayResult,
    to_realized_event
)


SECOND = timedelta(seconds=1)


class IncrementalStatus(str, Enum):

    PENDING = "pending"

    OPEN = "open"

    SETTLED = "settled"

    LIQUIDATED = "liquidated"

    NO_ENTRY = "no_entry"

    ENTRY_TIMEOUT = "entry_timeout"

    CANCELLED = "cancelled"

    UNRESOLVED = "unresolved"

    ENTRY_REJECTED = "entry_rejected"


class IncrementalExecutionError(ValueError):

    pass

class IncrementalExecution:

    def __init__(
        self,
        lifecycle,
        request: TradeRequest,
        config: ExecutionConfig,
        *,
        exit_deadline,
        settings: ReplaySettings = ReplaySettings(),
        extrema_order: ExtremaOrder = (
            ExtremaOrder.FAVORABLE_FIRST
        ),
        flatten_at=None,
        entry_validator=None
    ):

        if not isinstance(request, TradeRequest):

            raise TypeError("Invalid trade request")

        if not isinstance(config, ExecutionConfig):

            raise TypeError("Invalid execution configuration")

        if not isinstance(settings, ReplaySettings):

            raise TypeError("Invalid replay settings")

        if not isinstance(extrema_order, ExtremaOrder):

            raise TypeError("Invalid extrema order")

        deadline = normalize_timestamp(exit_deadline)

        if deadline.microsecond != 0:

            raise ValueError("Deadline must be second-aligned")

        if deadline <= request.submitted_at:

            raise ValueError("Deadline precedes execution window")

        if flatten_at is not None:

            flatten_at = normalize_timestamp(flatten_at)

            if flatten_at.microsecond != 0:

                raise ValueError(
                    "Flatten time must be second-aligned"
                )

            if not (
                request.submitted_at
                < flatten_at
                < deadline
            ):

                raise ValueError(
                    "Flatten time must be between "
                    "submission and deadline"
                )

        self.flatten_at = flatten_at

        if (
            entry_validator is not None
            and not callable(entry_validator)
        ):
            raise TypeError(
                "Entry validator must be callable"
            )

        self.entry_validator = entry_validator

        self.entry_rejection: EntryRejection | None = None

        account = lifecycle.account

        if (
            not account.is_active
            or not account.has_active_session
            or account.session_locked
            or account.terminal_liquidation_pending
            or account.unrealized_pnl_cents != 0
        ):

            raise IncrementalExecutionError(
                "Expected an active, unlocked, flat account"
            )

        if (
            account.last_event_timestamp is not None

            and request.submitted_at
            < account.last_event_timestamp
        ):

            raise IncrementalExecutionError(
                "Order precedes last account event"
            )

        self.lifecycle = lifecycle

        self.request = request

        self.config = config

        self.settings = settings

        self.extrema_order = extrema_order

        self.exit_deadline = deadline

        self.earliest_entry = ceil_second(
            request.submitted_at
        )

        self.status = IncrementalStatus.PENDING

        self.position: Position | None = None

        self.result: AccountReplayResult | None = None

        self.finished_at = None

        self.clock = request.submitted_at

        self.last_bar_timestamp = None

        self.marks_processed = 0

        self.observed_bars = 0

        self.ambiguous = False

        self.gap_stop = False

        self.missing_seconds_while_open = 0

        self._open_cursor = None

    @property
    def pending(self) -> bool:

        return self.status is IncrementalStatus.PENDING

    @property
    def is_open(self) -> bool:

        return self.status is IncrementalStatus.OPEN

    @property
    def done(self) -> bool:

        return not (
            self.pending or self.is_open
        )

    @property
    def trade(self) -> ClosedTrade | None:

        if self.result is None:

            return None

        return self.result.settled_trade

    @property
    def entry_wait_seconds(self) -> int | None:

        if self.position is None:

            return None

        return (
            self.position.entry.bar_timestamp
            - self.earliest_entry
        ) // SECOND

    @property
    def entry_cutoff(self):

        if self.flatten_at is not None:

            return self.flatten_at

        return self.exit_deadline

    @property
    def entry_expiration(self):

        delay = self.settings.maximum_entry_delay_seconds

        if delay is None:

            return self.entry_cutoff

        return min(
            self.entry_cutoff,

            self.earliest_entry
            + timedelta(seconds=delay + 1)
        )

    def _finish(self, status, timestamp):

        self.status = status

        self.finished_at = timestamp

    def _fail(self, message):

        self.status = IncrementalStatus.UNRESOLVED

        raise IncrementalExecutionError(message)

    def advance_to(self, timestamp):

        """
        Advance the execution information clock.

        The caller must first deliver all completed
        observed candles available through timestamp.
        """

        timestamp = normalize_timestamp(timestamp)

        if timestamp < self.clock:

            raise IncrementalExecutionError(
                "Execution clock cannot move backward"
            )

        if self.done:

            return

        self.clock = timestamp

        if self.pending:

            expiration = self.entry_expiration

            if timestamp >= expiration:

                status = (
                    IncrementalStatus.NO_ENTRY

                    if expiration == self.entry_cutoff

                    else IncrementalStatus.ENTRY_TIMEOUT
                )

                self._finish(
                    status,
                    expiration
                )

            return

        if (
            self.is_open
            and timestamp >= self.exit_deadline
        ):

            self.missing_seconds_while_open += (
                self.exit_deadline - self._open_cursor
            ) // SECOND

            self._fail(
                "Open position has no observed "
                "terminal candle"
            )

    def _enter(self, bar):

        self.lifecycle.advance_time(
            bar.timestamp
        )

        account = self.lifecycle.account

        if (
            not account.is_active
            or account.session_locked
        ):

            self._finish(
                IncrementalStatus.CANCELLED,
                bar.timestamp
            )

            return

        # Optional account authorization recheck.
        # This occurs before creating a position.

        if (
            self.entry_validator is not None
            and not self.entry_validator()
        ):

            self._finish(
                IncrementalStatus.CANCELLED,
                bar.end_timestamp
            )

            return

        # create_fill is a pure calculation.
        # At this point it is only a proposed fill.

        entry = create_fill(
            self.config,

            bar_timestamp=bar.timestamp,

            market_symbol=self.request.market_symbol,

            side=self.request.direction.entry_side,

            quantity=self.request.quantity,

            reference_price_ticks=bar.open_ticks,

            reason=FillReason.ENTRY
        )

        rejection = self.request.entry_rejection(
            entry.price_ticks
        )

        if rejection is not None:

            self.entry_rejection = rejection

            self._finish(
                IncrementalStatus.ENTRY_REJECTED,
                bar.end_timestamp
            )

            return

        # Commit the modeled entry only after
        # all pre-entry conditions are satisfied.

        self.position = Position(
            config=self.config,

            request=self.request,

            entry=entry
        )

        self.status = IncrementalStatus.OPEN

        self._open_cursor = bar.timestamp

    def _mark(self, bar, price_ticks):

        mark = create_equity_mark(
            self.position,

            bar.end_timestamp,

            price_ticks
        )

        accepted = (
            self.lifecycle.process_historical_position_event(
                EquityUpdated(
                    timestamp=mark.timestamp,

                    unrealized_pnl_cents=(
                        mark.unrealized_pnl_cents
                    )
                )
            )
        )

        if not accepted:

            self._fail(
                "Account could not accept equity mark; "
                "historical settlement unresolved"
            )

        self.marks_processed += 1

        if self.lifecycle.account.is_active:

            return

        liquidation = create_liquidation_trade(
            self.position,
            mark
        )

        self.lifecycle.settle_terminal_liquidation(
            to_realized_event(liquidation)
        )

        self.result = AccountReplayResult(
            status=AccountReplayStatus.LIQUIDATED,

            marks_processed=self.marks_processed,

            settled_trade=liquidation,

            interruption_mark=mark
        )

        self._finish(
            IncrementalStatus.LIQUIDATED,

            liquidation.exit.available_at
        )

    def _settle(
        self,
        bar,
        reference_price_ticks,
        reason
    ):

        exit_fill = create_fill(
            self.config,

            bar_timestamp=bar.timestamp,

            market_symbol=self.request.market_symbol,

            side=self.request.direction.exit_side,

            quantity=self.request.quantity,

            reference_price_ticks=reference_price_ticks,

            reason=reason
        )

        trade = ClosedTrade(
            position=self.position,

            exit=exit_fill
        )

        accepted = (
            self.lifecycle.process_historical_position_event(
                to_realized_event(trade)
            )
        )

        if not accepted:

            self._fail(
                "Account could not settle historical exit"
            )

        self.result = AccountReplayResult(
            status=AccountReplayStatus.SETTLED,

            marks_processed=self.marks_processed,

            settled_trade=trade
        )

        self._finish(
            IncrementalStatus.SETTLED,

            trade.exit.available_at
        )

    def _process_open_bar(self, bar):

        position = self.position

        sign = position.direction.sign

        stop = position.stop_price_ticks

        target = position.target_price_ticks

        target_trigger = (
            target

            + sign
            * self.settings.target_penetration_ticks
        )

        opening_target = (
            sign * (bar.open_ticks - target_trigger)
            >= 0
        )

        opening_stop = (
            sign * (bar.open_ticks - stop)
            <= 0
        )

        # A resting profit-taking limit executes
        # at the modeled limit price.
        #
        # Do not trail equity using favorable
        # market prices beyond that fill.

        if opening_target:

            self._settle(
                bar,

                target,

                FillReason.TAKE_PROFIT
            )

            return

        # Process the observed opening price,
        # including any adverse entry slippage.

        self._mark(
            bar,
            bar.open_ticks
        )

        if self.done:

            if opening_stop:

                self.gap_stop = (
                    bar.open_ticks != stop
                )

            return

        if opening_stop:

            self.gap_stop = (
                bar.open_ticks != stop
            )

            self._settle(
                bar,

                bar.open_ticks,

                FillReason.STOP_LOSS
            )

            return

        if (
            self.flatten_at is not None

            and bar.timestamp >= self.flatten_at
        ):

            self._settle(
                bar,

                bar.open_ticks,

                FillReason.SESSION_END
            )

            return

        decision = evaluate_exit(
            position,

            bar,

            self.settings
        )

        order = self.extrema_order

        if decision.ambiguous:

            self.ambiguous = True

            policy = self.config.intrabar_policy

            if policy is IntrabarPolicy.UNRESOLVED:

                self._fail(
                    "Unresolved intrabar bracket ordering"
                )

            order = (
                ExtremaOrder.ADVERSE_FIRST

                if policy is IntrabarPolicy.STOP_FIRST

                else ExtremaOrder.FAVORABLE_FIRST
            )

        for price in ordered_extrema(
            position,
            bar,
            order
        ):

            stop_crossed = (
                sign * (price - stop) <= 0
            )

            target_crossed = (
                sign * (price - target_trigger) >= 0
            )

            if stop_crossed or target_crossed:

                reason = (
                    FillReason.STOP_LOSS

                    if stop_crossed

                    else FillReason.TAKE_PROFIT
                )

                reference = (
                    stop

                    if stop_crossed

                    else target
                )

                # Apply the modeled trigger price
                # rather than an extreme that may
                # occur after the position closes.

                self._mark(
                    bar,
                    reference
                )

                if self.is_open:

                    self._settle(
                        bar,
                        reference,
                        reason
                    )

                return

            self._mark(
                bar,
                price
            )

            if self.done:

                return

        # The position survived both extrema.

        self._mark(
            bar,
            bar.close_ticks
        )

        if self.done:

            return

        if bar.end_timestamp == self.exit_deadline:

            self._settle(
                bar,

                bar.close_ticks,

                FillReason.SESSION_END
            )

    def on_bar(self, bar):

        """
        Process exactly one completed one-second
        market candle.

        No future candle data is accepted.
        """

        if self.done:

            raise IncrementalExecutionError(
                "Execution has already finished"
            )

        validate_candles(
            (bar,),

            self.request.market_symbol
        )

        if (
            self.last_bar_timestamp is not None

            and bar.timestamp
            <= self.last_bar_timestamp
        ):

            raise IncrementalExecutionError(
                "Candles must be strictly chronological"
            )

        if bar.end_timestamp <= self.clock:

            raise IncrementalExecutionError(
                "Candle precedes execution clock"
            )

        if bar.end_timestamp > self.exit_deadline:

            self.advance_to(
                self.exit_deadline
            )

            return

        # Evaluate any pending-order timeout
        # before accepting this candle.

        if bar.timestamp >= self.clock:

            self.advance_to(
                bar.timestamp
            )

        if self.done:

            return

        self.last_bar_timestamp = bar.timestamp

        self.clock = bar.end_timestamp

        if bar.timestamp < self.earliest_entry:

            # The order was submitted after this
            # candle's opening price.

            return

        if self.pending:

            self._enter(bar)

        if not self.is_open:

            return

        self.missing_seconds_while_open += (
            bar.timestamp - self._open_cursor
        ) // SECOND

        self._open_cursor = bar.end_timestamp

        self.observed_bars += 1

        self._process_open_bar(bar)

    def cancel_pending(self, timestamp):

        timestamp = normalize_timestamp(timestamp)

        if not self.pending:

            raise IncrementalExecutionError(
                "Only pending orders can be cancelled"
            )

        if timestamp < self.clock:

            raise IncrementalExecutionError(
                "Cancellation precedes execution clock"
            )

        self.clock = timestamp

        self._finish(
            IncrementalStatus.CANCELLED,

            timestamp
        )