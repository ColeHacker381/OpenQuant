from datetime import timedelta

from .enums import FillReason

from .positions import Position, ClosedTrade

from .equity_path import EquityMark

from .fills import create_fill


SECOND = timedelta(seconds=1)


def create_liquidation_trade(
    position: Position,
    mark: EquityMark
) -> ClosedTrade:

    """
    Close a position at the first modeled
    terminal breach mark.

    Apply configured market-exit slippage
    and the ordinary exit commission.
    """

    if not isinstance(position, Position):

        raise TypeError("Invalid position")

    if not isinstance(mark, EquityMark):

        raise TypeError("Invalid liquidation mark")

    if mark.timestamp < position.entry.available_at:

        raise ValueError(
            "Liquidation precedes position entry"
        )

    expected_unrealized = (
        position.unrealized_pnl_cents(
            mark.market_price_ticks
        )
    )

    if (
        mark.gross_unrealized_pnl_cents
        != expected_unrealized
    ):

        raise ValueError(
            "Liquidation mark differs from position"
        )

    if (
        mark.entry_commission_cents
        != position.entry.commission_cents
    ):

        raise ValueError(
            "Liquidation commission mismatch"
        )

    exit_fill = create_fill(
        position.config,

        bar_timestamp=mark.timestamp - SECOND,

        market_symbol=position.request.market_symbol,

        side=position.direction.exit_side,

        quantity=position.quantity,

        reference_price_ticks=mark.market_price_ticks,

        reason=FillReason.ACCOUNT_LIQUIDATION
    )

    trade = ClosedTrade(
        position=position,

        exit=exit_fill
    )

    # Liquidation should reduce equity by the
    # additional exit costs only, relative to
    # the marked equity at the breach.

    slippage_cents = position.instrument.pnl_cents(
        position.config.costs.market_exit_slippage_ticks,
        position.quantity
    )

    expected_net_pnl = (
        mark.unrealized_pnl_cents
        - slippage_cents
        - exit_fill.commission_cents
    )

    if trade.net_pnl_cents != expected_net_pnl:

        raise ValueError(
            "Liquidation accounting mismatch"
        )

    return trade