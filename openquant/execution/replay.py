from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from bisect import bisect_left
from .orders import TradeRequest, EntryRejection

from ..market.instruments import require_integer

from ..market.models import (
    OHLCVBar,
    BarInterval,
    normalize_timestamp
)

from .config import ExecutionConfig

from .enums import (
    TradeDirection,
    FillReason,
    IntrabarPolicy
)

from .orders import TradeRequest

from .positions import Position, ClosedTrade

from .fills import create_fill


SECOND = timedelta(seconds=1)


class ReplayStatus(str, Enum):

    CLOSED = "closed"

    NO_ENTRY = "no_entry"

    ENTRY_TIMEOUT = "entry_timeout"

    AMBIGUOUS = "ambiguous"

    OPEN_AT_DEADLINE = "open_at_deadline"

    ENTRY_REJECTED = "entry_rejected"


@dataclass(frozen=True)
class ReplaySettings:

    target_penetration_ticks: int = 1

    maximum_entry_delay_seconds: int | None = 10

    def __post_init__(self):

        require_integer(
            self.target_penetration_ticks,
            "Target penetration",
            0
        )

        if self.maximum_entry_delay_seconds is not None:

            require_integer(
                self.maximum_entry_delay_seconds,
                "Maximum entry delay",
                0
            )


@dataclass(frozen=True)
class ReplayResult:

    status: ReplayStatus

    position: Position | None = None

    trade: ClosedTrade | None = None

    ambiguous: bool = False

    gap_stop: bool = False

    maximum_adverse_excursion_ticks: int = 0

    maximum_favorable_excursion_ticks: int = 0

    entry_wait_seconds: int | None = None

    missing_seconds_while_open: int = 0

    observed_bars: int = 0

    entry_rejection: EntryRejection | None = None

    entry_decision_at: datetime | None = None

    @property
    def closed(self) -> bool:

        return self.status is ReplayStatus.CLOSED

    @property
    def net_pnl_cents(self) -> int | None:

        if self.trade is None:
            return None

        return self.trade.net_pnl_cents

    @property
    def mae_cents(self) -> int | None:

        if self.position is None:
            return None

        return self.position.instrument.pnl_cents(
            self.maximum_adverse_excursion_ticks,
            self.position.quantity
        )

    @property
    def mfe_cents(self) -> int | None:

        if self.position is None:
            return None

        return self.position.instrument.pnl_cents(
            self.maximum_favorable_excursion_ticks,
            self.position.quantity
        )

def validate_candles(candles, market_symbol):

    previous = None

    for bar in candles:

        if not isinstance(bar, OHLCVBar):
            raise TypeError("Expected OHLCV candles")

        if bar.interval is not BarInterval.SECOND_1:
            raise ValueError(
                "Execution requires one-second candles"
            )

        if bar.symbol != market_symbol:
            raise ValueError(
                "Candle contract differs from request"
            )

        if bar.timestamp.microsecond != 0:
            raise ValueError(
                "Candle must be second-aligned"
            )

        if bar.low_ticks <= 0:
            raise ValueError("Invalid market price")

        if (
            previous is not None
            and bar.timestamp <= previous
        ):
            raise ValueError(
                "Candles must be strictly ordered"
            )

        previous = bar.timestamp

@dataclass(frozen=True)
class PreparedReplay:

    bars: tuple[OHLCVBar, ...]

    market_symbol: str

    def __post_init__(self):

        if (
            not isinstance(self.market_symbol, str)
            or not self.market_symbol.strip()
        ):
            raise ValueError("Invalid market symbol")

        source = tuple(self.bars)

        validate_candles(
            source,
            self.market_symbol
        )

        object.__setattr__(
            self,
            "bars",
            source
        )


def ceil_second(timestamp: datetime) -> datetime:

    timestamp = normalize_timestamp(timestamp)

    aligned = timestamp.replace(microsecond=0)

    if timestamp == aligned:
        return aligned

    return aligned + SECOND

@dataclass(frozen=True)
class ExitDecision:

    reason: FillReason | None = None

    reference_price_ticks: int | None = None

    ambiguous: bool = False

    gap_stop: bool = False


def evaluate_exit(
    position: Position,
    bar: OHLCVBar,
    settings: ReplaySettings
) -> ExitDecision:

    sign = position.direction.sign

    stop = position.stop_price_ticks

    target = position.target_price_ticks

    penetration = (
        settings.target_penetration_ticks
    )

    target_trigger = (
        target + sign * penetration
    )

    # Opening prices precede the remaining
    # extrema of the same observed candle.

    if sign * (bar.open_ticks - stop) <= 0:

        return ExitDecision(
            reason=FillReason.STOP_LOSS,

            reference_price_ticks=bar.open_ticks,

            gap_stop=(
                bar.open_ticks != stop
            )
        )

    if sign * (bar.open_ticks - target_trigger) >= 0:

        return ExitDecision(
            reason=FillReason.TAKE_PROFIT,

            reference_price_ticks=target
        )

    if position.direction is TradeDirection.LONG:

        stop_hit = bar.low_ticks <= stop

        target_hit = (
            bar.high_ticks >= target_trigger
        )

    else:

        stop_hit = bar.high_ticks >= stop

        target_hit = (
            bar.low_ticks <= target_trigger
        )

    if stop_hit and target_hit:

        policy = position.config.intrabar_policy

        if policy is IntrabarPolicy.UNRESOLVED:

            return ExitDecision(
                ambiguous=True
            )

        if policy is IntrabarPolicy.STOP_FIRST:

            return ExitDecision(
                reason=FillReason.STOP_LOSS,
                reference_price_ticks=stop,
                ambiguous=True
            )

        return ExitDecision(
            reason=FillReason.TAKE_PROFIT,
            reference_price_ticks=target,
            ambiguous=True
        )

    if stop_hit:

        return ExitDecision(
            reason=FillReason.STOP_LOSS,
            reference_price_ticks=stop
        )

    if target_hit:

        return ExitDecision(
            reason=FillReason.TAKE_PROFIT,
            reference_price_ticks=target
        )

    return ExitDecision()

def replay_trade(
    request: TradeRequest,
    config: ExecutionConfig,
    candles,
    *,
    exit_deadline: datetime,
    settings: ReplaySettings = ReplaySettings(),
    flatten_at: datetime | None = None
) -> ReplayResult:

    if not isinstance(request, TradeRequest):
        raise TypeError("Invalid trade request")

    if not isinstance(config, ExecutionConfig):
        raise TypeError("Invalid execution configuration")

    if not isinstance(settings, ReplaySettings):
        raise TypeError("Invalid replay settings")

    deadline = normalize_timestamp(exit_deadline)

    if deadline.microsecond != 0:
        raise ValueError("Deadline must be second-aligned")

    if deadline <= request.submitted_at:
        raise ValueError("Deadline precedes trading window")

    if flatten_at is not None:

        flatten_at = normalize_timestamp(flatten_at)

        if flatten_at.microsecond != 0:
            raise ValueError(
                "Flatten time must be second-aligned"
            )

        if not request.submitted_at < flatten_at < deadline:
            raise ValueError(
                "Flatten time must be between "
                "submission and deadline"
            )

    entry_cutoff = (
        deadline
        if flatten_at is None
        else flatten_at
    )

    if isinstance(candles, PreparedReplay):

        if candles.market_symbol != request.market_symbol:

            raise ValueError(
                "Prepared source contract differs "
                "from request"
            )

        source = candles.bars

    else:

        source = tuple(candles)

        validate_candles(
            source,
            request.market_symbol
        )

    earliest_entry = ceil_second(
        request.submitted_at
    )

    start_index = bisect_left(
        source,
        earliest_entry,
        key=lambda bar: bar.timestamp
    )

    # Match the incremental pending-order clock
    # when early flattening is requested.

    if flatten_at is not None:

        delay = settings.maximum_entry_delay_seconds

        expiration = (
            entry_cutoff
            if delay is None
            else min(
                entry_cutoff,
                earliest_entry
                + timedelta(seconds=delay + 1)
            )
        )

        if (
            start_index >= len(source)
            or source[start_index].timestamp >= expiration
        ):

            status = (
                ReplayStatus.NO_ENTRY
                if expiration == entry_cutoff
                else ReplayStatus.ENTRY_TIMEOUT
            )

            return ReplayResult(status=status)

    if start_index >= len(source):

        return ReplayResult(
            status=ReplayStatus.NO_ENTRY
        )

    first = source[start_index]

    if first.end_timestamp > entry_cutoff:

        return ReplayResult(
            status=ReplayStatus.NO_ENTRY
        )

    entry_wait = (
        first.timestamp - earliest_entry
    ) // SECOND

    if (
        settings.maximum_entry_delay_seconds is not None
        and entry_wait
        > settings.maximum_entry_delay_seconds
    ):

        return ReplayResult(
            status=ReplayStatus.ENTRY_TIMEOUT,
            entry_wait_seconds=entry_wait
        )

    entry = create_fill(
        config,

        bar_timestamp=first.timestamp,

        market_symbol=request.market_symbol,

        side=request.direction.entry_side,

        quantity=request.quantity,

        reference_price_ticks=first.open_ticks,

        reason=FillReason.ENTRY
    )

    rejection = request.entry_rejection(
        entry.price_ticks
    )

    if rejection is not None:

        return ReplayResult(
            status=ReplayStatus.ENTRY_REJECTED,

            entry_wait_seconds=entry_wait,

            entry_rejection=rejection,

            entry_decision_at=first.end_timestamp
        )

    position = Position(
        config=config,
        request=request,
        entry=entry
    )

    mae = 0
    mfe = 0

    missing_seconds = 0
    observed_bars = 0

    cursor = first.timestamp

    ambiguous = False
    gap_stop = False

    def mark(price_ticks):

        nonlocal mae, mfe

        movement = position.movement_ticks(
            price_ticks
        )

        mae = max(mae, -movement)

        mfe = max(mfe, movement)

    def finish(status, trade=None):

        return ReplayResult(
            status=status,

            position=position,

            trade=trade,

            ambiguous=ambiguous,

            gap_stop=gap_stop,

            maximum_adverse_excursion_ticks=mae,

            maximum_favorable_excursion_ticks=mfe,

            entry_wait_seconds=entry_wait,

            missing_seconds_while_open=missing_seconds,

            observed_bars=observed_bars
        )

    def close_position(bar, reference, reason):

        exit_fill = create_fill(
            config,

            bar_timestamp=bar.timestamp,

            market_symbol=request.market_symbol,

            side=request.direction.exit_side,

            quantity=request.quantity,

            reference_price_ticks=reference,

            reason=reason
        )

        trade = ClosedTrade(
            position=position,
            exit=exit_fill
        )

        return finish(
            ReplayStatus.CLOSED,
            trade
        )

    for index in range(start_index, len(source)):

        bar = source[index]

        # The deadline is an exclusive market
        # data boundary.

        if bar.end_timestamp > deadline:
            break

        missing_seconds += (
            bar.timestamp - cursor
        ) // SECOND

        observed_bars += 1

        cursor = bar.end_timestamp

        # The opening market price is an
        # observed mark while the position
        # is being modeled as open.

        mark(bar.open_ticks)

        # At the flatten time, resting brackets
        # can still execute at the opening price.
        # Otherwise flatten at the first observed
        # opening, without inspecting later extrema.

        if (
            flatten_at is not None
            and bar.timestamp >= flatten_at
        ):

            sign = position.direction.sign

            stop = position.stop_price_ticks
            target = position.target_price_ticks

            trigger = (
                target
                + sign * settings.target_penetration_ticks
            )

            if sign * (bar.open_ticks - stop) <= 0:

                gap_stop = bar.open_ticks != stop

                return close_position(
                    bar,
                    bar.open_ticks,
                    FillReason.STOP_LOSS
                )

            if sign * (bar.open_ticks - trigger) >= 0:

                mark(target)

                return close_position(
                    bar,
                    target,
                    FillReason.TAKE_PROFIT
                )

            return close_position(
                bar,
                bar.open_ticks,
                FillReason.SESSION_END
            )

        decision = evaluate_exit(
            position,
            bar,
            settings
        )

        ambiguous = (
            ambiguous or decision.ambiguous
        )

        gap_stop = (
            gap_stop or decision.gap_stop
        )

        if (
            decision.ambiguous
            and decision.reason is None
        ):

            return finish(
                ReplayStatus.AMBIGUOUS
            )

        if decision.reason is not None:

            # Do not include the full high/low
            # of an exit candle.

            mark(decision.reference_price_ticks)

            return close_position(
                bar,
                decision.reference_price_ticks,
                decision.reason
            )

        # Position survived this entire candle.
        # Its full range is available for
        # excursion measurements.

        mark(bar.high_ticks)

        mark(bar.low_ticks)

        if bar.end_timestamp == deadline:

            # Preplanned exit at the close of
            # the final scheduled candle.

            return close_position(
                bar,
                bar.close_ticks,
                FillReason.SESSION_END
            )

    # No observed candle ended exactly at the
    # deadline. Do not retrospectively pretend
    # that we exited at an earlier candle.

    missing_seconds += (
        deadline - cursor
    ) // SECOND

    return finish(
        ReplayStatus.OPEN_AT_DEADLINE
    )

