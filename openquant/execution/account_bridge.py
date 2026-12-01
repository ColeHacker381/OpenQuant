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


class AccountReplayStatus(str, Enum):

    SETTLED = "settled"

    INTERRUPTED = "interrupted"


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

        return (
            self.status
            is AccountReplayStatus.SETTLED
        )


def apply_trade_equity_trace(
    lifecycle,
    trace: TradeEquityTrace
) -> AccountReplayResult:

    if not isinstance(trace, TradeEquityTrace):

        raise TypeError("Invalid trade equity trace")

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

    if account.unrealized_pnl_cents != 0:

        raise AccountReplayError(
            "Expected an initially flat account"
        )

    processed_marks = 0

    for mark in trace.marks:

        processed = lifecycle.process(
            EquityUpdated(
                timestamp=mark.timestamp,

                unrealized_pnl_cents=(
                    mark.unrealized_pnl_cents
                )
            )
        )

        if processed is False:

            return AccountReplayResult(
                status=AccountReplayStatus.INTERRUPTED,

                marks_processed=processed_marks
            )

        processed_marks += 1

        if not lifecycle.account.is_active:

            return AccountReplayResult(
                status=AccountReplayStatus.INTERRUPTED,

                marks_processed=processed_marks,

                interruption_mark=mark
            )

    # Only settle the ordinary historical exit
    # if the account survived the equity path.

    processed = lifecycle.process(
        TradeRealized(
            timestamp=trade.exit.available_at,

            gross_pnl_cents=trade.gross_pnl_cents,

            commission_cents=trade.commission_cents,

            remaining_unrealized_pnl_cents=0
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

