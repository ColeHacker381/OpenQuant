from dataclasses import dataclass
from fractions import Fraction
import re

from ..market.instruments import require_integer

from .config import ExecutionConfig

from .enums import FillReason

from .orders import TradeRequest, Fill


@dataclass(frozen=True)
class Position:

    config: ExecutionConfig

    request: TradeRequest

    entry: Fill

    def __post_init__(self):

        if not isinstance(
            self.config,
            ExecutionConfig
        ):

            raise TypeError(
                "Invalid execution configuration"
            )

        if not isinstance(
            self.request,
            TradeRequest
        ):

            raise TypeError("Invalid trade request")

        if not isinstance(self.entry, Fill):

            raise TypeError("Invalid entry fill")

        if self.entry.reason is not FillReason.ENTRY:

            raise ValueError(
                "Position requires an entry fill"
            )

        if self.entry.side is not (
            self.request.direction.entry_side
        ):

            raise ValueError(
                "Entry side differs from request"
            )

        if self.entry.quantity != self.request.quantity:

            raise ValueError(
                "Entry quantity differs from request"
            )

        rejection = self.request.entry_rejection(
            self.entry.price_ticks
        )

        if rejection is not None:
            raise ValueError(
                f"Infeasible entry geometry: "
                f"{rejection.value}"
            )

        if (
            self.entry.market_symbol
            != self.request.market_symbol
        ):

            raise ValueError(
                "Entry contract differs from request"
            )

        if (
            self.entry.bar_timestamp
            < self.request.submitted_at
        ):

            raise ValueError(
                "Entry precedes order submission"
            )

        root = re.escape(
            self.config.market_instrument.symbol
        )

        if not re.fullmatch(
            root + r"[HMUZ][0-9]{1,2}",
            self.request.market_symbol
        ):

            raise ValueError(
                "Unexpected quarterly market contract"
            )

        if (
            self.stop_price_ticks <= 0
            or self.target_price_ticks <= 0
        ):

            raise ValueError(
                "Invalid protective price levels"
            )

    @property
    def direction(self):

        return self.request.direction

    @property
    def quantity(self) -> int:

        return self.entry.quantity

    @property
    def instrument(self):

        return self.config.execution_instrument

    @property
    def entry_price_ticks(self) -> int:

        return self.entry.price_ticks

    @property
    def stop_price_ticks(self) -> int:

        return (
            self.entry_price_ticks

            - self.direction.sign
            * self.request.stop_distance_ticks
        )

    @property
    def target_price_ticks(self) -> int:

        if self.request.anchored_target is not None:

            return (
                self.request.anchored_target.price_ticks
            )

        return (
            self.entry_price_ticks

            + self.direction.sign
            * self.request.target_distance_ticks
        )

    @property
    def initial_risk_cents(self) -> int:

        return self.instrument.pnl_cents(
            self.request.stop_distance_ticks,
            self.quantity
        )

    @property
    def potential_reward_cents(self) -> int:

        return self.instrument.pnl_cents(
            self.target_distance_ticks,
            self.quantity
        )

    @property
    def reward_risk(self) -> Fraction:

        return Fraction(
            self.potential_reward_cents,
            self.initial_risk_cents
        )

    def movement_ticks(
        self,
        price_ticks: int
    ) -> int:

        require_integer(
            price_ticks,
            "Market price",
            1
        )

        return (
            price_ticks
            - self.entry_price_ticks
        ) * self.direction.sign

    def unrealized_pnl_cents(
        self,
        market_price_ticks: int
    ) -> int:

        return self.instrument.pnl_cents(
            self.movement_ticks(
                market_price_ticks
            ),
            self.quantity
        )

    @property
    def target_distance_ticks(self) -> int:

        return self.direction.sign * (
            self.target_price_ticks
            - self.entry_price_ticks
        )

    @property
    def planned_reward_risk(self) -> Fraction:

        return Fraction(
            self.request.target_distance_ticks,
            self.request.stop_distance_ticks
        )

@dataclass(frozen=True)
class ClosedTrade:

    position: Position

    exit: Fill

    def __post_init__(self):

        if not isinstance(
            self.position,
            Position
        ):

            raise TypeError("Invalid position")

        if not isinstance(self.exit, Fill):

            raise TypeError("Invalid exit fill")

        if self.exit.reason is FillReason.ENTRY:

            raise ValueError(
                "Exit cannot have entry reason"
            )

        if self.exit.side is not (
            self.position.direction.exit_side
        ):

            raise ValueError(
                "Incorrect position closing side"
            )

        if (
            self.exit.quantity
            != self.position.quantity
        ):

            raise ValueError(
                "Partial exits are not supported"
            )

        if (
            self.exit.market_symbol
            != self.position.request.market_symbol
        ):

            raise ValueError(
                "Exit contract differs from position"
            )

        if (
            self.exit.bar_timestamp
            < self.position.entry.bar_timestamp
        ):

            raise ValueError(
                "Exit precedes entry"
            )

    @property
    def gross_pnl_cents(self) -> int:

        return self.position.unrealized_pnl_cents(
            self.exit.price_ticks
        )

    @property
    def commission_cents(self) -> int:

        return (
            self.position.entry.commission_cents
            + self.exit.commission_cents
        )

    @property
    def net_pnl_cents(self) -> int:

        return (
            self.gross_pnl_cents
            - self.commission_cents
        )

    @property
    def gross_return_r(self) -> Fraction:

        return Fraction(
            self.gross_pnl_cents,
            self.position.initial_risk_cents
        )

    @property
    def net_return_r(self) -> Fraction:

        return Fraction(
            self.net_pnl_cents,
            self.position.initial_risk_cents
        )

    @property
    def winning(self) -> bool:

        return self.net_pnl_cents > 0

    @property
    def losing(self) -> bool:

        return self.net_pnl_cents < 0

    @property
    def breakeven(self) -> bool:

        return self.net_pnl_cents == 0

    @property
    def elapsed_bar_seconds(self) -> int:

        return int(
            (
                self.exit.bar_timestamp
                - self.position.entry.bar_timestamp
            ).total_seconds()
        )

    @property
    def exit_reason(self) -> FillReason:

        return self.exit.reason