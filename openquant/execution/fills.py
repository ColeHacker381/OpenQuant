from datetime import datetime

from .config import ExecutionConfig
from .enums import OrderSide, FillReason
from .orders import Fill


def create_fill(
    config: ExecutionConfig,
    *,
    bar_timestamp: datetime,
    market_symbol: str,
    side: OrderSide,
    quantity: int,
    reference_price_ticks: int,
    reason: FillReason
) -> Fill:

    if not isinstance(config, ExecutionConfig):

        raise TypeError(
            "Invalid execution configuration"
        )

    price_ticks = config.costs.fill_price_ticks(
        reference_price_ticks,
        side,
        reason
    )

    commission = config.costs.commission_cents(
        quantity
    )

    return Fill(
        bar_timestamp=bar_timestamp,

        market_symbol=market_symbol,

        side=side,

        quantity=quantity,

        price_ticks=price_ticks,

        reason=reason,

        commission_cents=commission
    )