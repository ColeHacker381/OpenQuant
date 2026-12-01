from enum import Enum


class OrderSide(str, Enum):

    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "OrderSide":

        if self is OrderSide.BUY:
            return OrderSide.SELL

        return OrderSide.BUY


class TradeDirection(str, Enum):

    LONG = "long"
    SHORT = "short"

    @property
    def sign(self) -> int:

        if self is TradeDirection.LONG:
            return 1

        return -1

    @property
    def entry_side(self) -> OrderSide:

        if self is TradeDirection.LONG:
            return OrderSide.BUY

        return OrderSide.SELL

    @property
    def exit_side(self) -> OrderSide:

        return self.entry_side.opposite


class FillReason(str, Enum):

    ENTRY = "entry"

    STOP_LOSS = "stop_loss"

    TAKE_PROFIT = "take_profit"

    SESSION_END = "session_end"

    STRATEGY_EXIT = "strategy_exit"

    ACCOUNT_LIQUIDATION = "account_liquidation"


class IntrabarPolicy(str, Enum):

    STOP_FIRST = "stop_first"

    TARGET_FIRST = "target_first"

    UNRESOLVED = "unresolved"