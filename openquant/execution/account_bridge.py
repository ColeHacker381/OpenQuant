from dataclasses import dataclass
from enum import Enum

from ..simulation.events import (
    EquityUpdated,
    TradeRealized
)

from .positions import ClosedTrade

from .equity_path import (
    TradeEquityTrace,
    EquityMark
)

from .liquidation import (
    create_liquidation_trade
)


class AccountReplayStatus(str, Enum):

    SETTLED = "settled"

    INTERRUPTED = "interrupted"

    LIQUIDATED = "liquidated"


class AccountReplayError(ValueError):

    pass


@dataclass(frozen=True)
class AccountReplayResult:

    status: AccountReplayStatus

    marks_processed: int

    settled_trade: ClosedTrade | None = None

    interruption_mark: EquityMark | None = None

    @property
    def settled(self) -> bool:

        # Preserve the original meaning:
        # ordinary historical exit settled.

        return (
            self.status
            is AccountReplayStatus.SETTLED
        )

    @property
    def liquidated(self) -> bool:

        return (
            self.status
            is AccountReplayStatus.LIQUIDATED
        )

    @property
    def financially_settled(self) -> bool:

        return self.settled or self.liquidated

    @property
    def realized_pnl_cents(self) -> int | None:

        if self.settled_trade is None:

            return None

        return self.settled_trade.net_pnl_cents


def to_realized_event(
    trade: ClosedTrade
) -> TradeRealized:

    return TradeRealized(
        timestamp=trade.exit.available_at,

        gross_pnl_cents=trade.gross_pnl_cents,

        commission_cents=trade.commission_cents,

        remaining_unrealized_pnl_cents=0
    )


def apply_trade_equity_trace(
    lifecycle,
    trace: TradeEquityTrace,
    *,
    liquidate_on_breach: bool = True
) -> AccountReplayResult:

    if not isinstance(trace, TradeEquityTrace):

        raise TypeError(
            "Invalid trade equity trace"
        )

    if type(liquidate_on_breach) is not bool:

        raise TypeError(
            "Invalid liquidation flag"
        )

    trade = trace.trade

    if trade is None:

        raise AccountReplayError(
            "Expected a resolved historical trade"
        )

    account = lifecycle.account

    if not account.is_active:

        raise AccountReplayError(
            "Account is not active"
        )

    if not account.has_active_session:

        raise AccountReplayError(
            "Account has no active trading session"
        )

    if account.session_locked:

        raise AccountReplayError(
            "Account session is locked"
        )

    if account.terminal_liquidation_pending:

        raise AccountReplayError(
            "Terminal liquidation is pending"
        )

    if account.unrealized_pnl_cents != 0:

        raise AccountReplayError(
            "Expected an initially flat account"
        )

    processed_marks = 0

    for mark in trace.marks:

        processed = (
            lifecycle.process_historical_position_event(
                EquityUpdated(
                    timestamp=mark.timestamp,

                    unrealized_pnl_cents=(
                        mark.unrealized_pnl_cents
                    )
                )
            )
        )

        if processed is False:

            # For example, evaluation expiration
            # prevented acceptance of this mark.
            #
            # Do not use an unaccepted market mark
            # to manufacture a liquidation fill.

            return AccountReplayResult(
                status=AccountReplayStatus.INTERRUPTED,

                marks_processed=processed_marks
            )

        processed_marks += 1

        if not lifecycle.account.is_active:

            if not liquidate_on_breach:

                return AccountReplayResult(
                    status=AccountReplayStatus.INTERRUPTED,

                    marks_processed=processed_marks,

                    interruption_mark=mark
                )

            liquidation = create_liquidation_trade(
                trade.position,
                mark
            )

            lifecycle.settle_terminal_liquidation(
                to_realized_event(liquidation)
            )

            return AccountReplayResult(
                status=AccountReplayStatus.LIQUIDATED,

                marks_processed=processed_marks,

                settled_trade=liquidation,

                interruption_mark=mark
            )

    # Account survived all pre-exit equity marks.
    #
    # A normal realized exit may itself cause
    # termination, but it is already settled.

    processed = (
        lifecycle.process_historical_position_event(
            to_realized_event(trade)
        )
    )

    if processed is False:

        return AccountReplayResult(
            status=AccountReplayStatus.INTERRUPTED,

            marks_processed=processed_marks
        )

    return AccountReplayResult(
        status=AccountReplayStatus.SETTLED,

        marks_processed=processed_marks,

        settled_trade=trade
    )