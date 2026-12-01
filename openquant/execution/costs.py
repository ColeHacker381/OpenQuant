from dataclasses import dataclass

from ..market.instruments import require_integer

from .enums import FillReason, OrderSide


@dataclass(frozen=True)
class ExecutionCosts:

    commission_per_side_cents: int = 0

    entry_slippage_ticks: int = 0

    stop_slippage_ticks: int = 0

    market_exit_slippage_ticks: int = 0

    def __post_init__(self):

        for name in (
            "commission_per_side_cents",
            "entry_slippage_ticks",
            "stop_slippage_ticks",
            "market_exit_slippage_ticks"
        ):

            require_integer(
                getattr(self, name),
                name,
                0
            )

    def commission_cents(
        self,
        quantity: int
    ) -> int:

        require_integer(quantity, "Quantity", 1)

        return (
            quantity
            * self.commission_per_side_cents
        )

    def round_trip_commission_cents(
        self,
        quantity: int
    ) -> int:

        return 2 * self.commission_cents(quantity)

    def slippage_ticks(
        self,
        reason: FillReason
    ) -> int:

        if not isinstance(reason, FillReason):

            raise TypeError("Invalid fill reason")

        if reason is FillReason.ENTRY:

            return self.entry_slippage_ticks

        if reason is FillReason.STOP_LOSS:

            return self.stop_slippage_ticks

        if reason is FillReason.TAKE_PROFIT:

            return 0

        return self.market_exit_slippage_ticks

    def fill_price_ticks(
        self,
        reference_price_ticks: int,
        side: OrderSide,
        reason: FillReason
    ) -> int:

        require_integer(
            reference_price_ticks,
            "Reference price",
            1
        )

        if not isinstance(side, OrderSide):

            raise TypeError("Invalid order side")

        slippage = self.slippage_ticks(reason)

        direction = (
            1 if side is OrderSide.BUY else -1
        )

        price = (
            reference_price_ticks
            + direction * slippage
        )

        if price <= 0:

            raise ValueError(
                "Nonpositive price after slippage"
            )

        return price

