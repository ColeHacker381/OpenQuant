from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from ..execution import (
    ClosedTrade,
    IncrementalStatus,
    TradeDirection,
    EntryRejection
)

from ..market.windows import ResolvedWindow

from .base import SignalIntent
from .snapshot import MarketSnapshot


@dataclass(frozen=True)
class StrategyAccountView:

    as_of: datetime

    stage: str

    status: str

    balance_cents: int

    equity_cents: int

    remaining_loss_distance_cents: int | None

    session_pnl_cents: int

    session_trade_count: int

    session_locked: bool

    execution_status: IncrementalStatus | None

    @property
    def available(self) -> bool:

        return (
            self.status == "active"

            and not self.session_locked

            and self.execution_status is None
        )


@dataclass(frozen=True)
class ExecutionFeedback:

    submitted_at: datetime

    finished_at: datetime

    direction: TradeDirection

    status: IncrementalStatus

    trade: ClosedTrade | None = None

    entry_rejection: EntryRejection | None = None

    @property
    def net_pnl_cents(self) -> int | None:

        if self.trade is None:

            return None

        return self.trade.net_pnl_cents

    @property
    def winning(self) -> bool:

        return (
            self.net_pnl_cents is not None

            and self.net_pnl_cents > 0
        )

    @property
    def losing(self) -> bool:

        return (
            self.net_pnl_cents is not None

            and self.net_pnl_cents < 0
        )

    @property
    def liquidated(self) -> bool:

        return (
            self.status
            is IncrementalStatus.LIQUIDATED
        )


class StatefulStrategy(Protocol):

    def on_window_start(
        self,
        window: ResolvedWindow
    ) -> None:

        ...

    def on_bar(
        self,
        snapshot: MarketSnapshot,
        account: StrategyAccountView
    ) -> SignalIntent | None:

        ...

    def on_execution(
        self,
        feedback: ExecutionFeedback
    ) -> None:

        ...

    def on_window_end(
        self,
        window: ResolvedWindow
    ) -> None:

        ...