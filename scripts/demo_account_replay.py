from datetime import date, timedelta

from openquant.market import (
    HistoricalDataset,
    BarInterval
)

from openquant.propfirm.prop_firm import PropFirm

from openquant.propfirm.revision import (
    FirmRevision,
    RevisionMetadata
)

from openquant.propfirm.ruleset import (
    Ruleset,
    EvaluationRules,
    FundedRules,
    DrawdownRules,
    DrawdownType,
    BalanceReference,
    FeeRules,
    PayoutRules
)

from openquant.simulation.lifecycle import (
    AccountLifecycle
)

from openquant.simulation.events import (
    SessionStarted
)

from openquant.execution import (
    TradeDirection,
    TradeRequest,
    ExtremaOrder,
    build_trade_equity_trace,
    apply_trade_equity_trace
)

from scripts.demo_sizing import build_config


def build_lifecycle(
    timestamp,
    *,
    drawdown_type,
    drawdown_amount,
    daily_loss=None,
    strict=True
):

    drawdown = DrawdownRules(
        type=drawdown_type,

        amount=drawdown_amount,

        reference=BalanceReference.EQUITY,

        breach_reference=BalanceReference.EQUITY,

        breach_on_equal=True
    )

    ruleset = Ruleset(
        account_name="Historical Replay Test",

        account_size=25_000,

        evaluation=EvaluationRules(
            profit_target=1_500,

            drawdown=drawdown,

            fees=FeeRules(),

            daily_loss=daily_loss
        ),

        funded=FundedRules(
            drawdown=drawdown,

            fees=FeeRules(),

            payout=PayoutRules(
                profit_split=0.9,

                minimum_amount=100
            )
        ),

        rules_verified=False
    )

    revision = FirmRevision(
        firm=PropFirm(
            name="OpenQuant Fictional Test",

            ruleset=ruleset
        ),

        metadata=RevisionMetadata()
    )

    lifecycle = AccountLifecycle.purchase(
        account_id="historical_test",

        revision=revision,

        timestamp=(
            timestamp - timedelta(seconds=1)
        ),

        require_verified=False,

        strict=strict
    )

    lifecycle.process(
        SessionStarted(
            timestamp=timestamp,

            session_id="historical_session"
        )
    )

    return lifecycle


def money(cents):

    if cents is None:
        return "N/A"

    return f"${cents / 100:,.2f}"


def print_account(
    lifecycle,
    result,
    trace
):

    account = lifecycle.account

    print(f"Replay status: {result.status.value}")

    print(f"Account status: {account.status.value}")

    print(
        f"Counterfactual ordinary exit: "
        f"{trace.trade.exit_reason.value}"
    )

    print(
        f"Counterfactual ordinary PnL: "
        f"{money(trace.trade.net_pnl_cents)}"
    )

    print(
        f"Equity marks processed: "
        f"{result.marks_processed:,}"
        f"/{len(trace.marks):,}"
    )

    print(
        f"Account balance: "
        f"{money(account.balance_cents)}"
    )

    print(
        f"Unrealized PnL: "
        f"{money(account.unrealized_pnl_cents)}"
    )

    print(
        f"Account equity: "
        f"{money(account.equity_cents)}"
    )

    print(
        f"High-water mark: "
        f"{money(account.high_water_mark_cents)}"
    )

    print(
        f"Drawdown floor: "
        f"{money(account.drawdown_floor_cents)}"
    )

    print(
        f"Realized trades: "
        f"{account.trade_count}"
    )

    if account.termination_reason is not None:

        print(
            f"Termination reason: "
            f"{account.termination_reason.value}"
        )

    if result.interruption_mark is not None:

        mark = result.interruption_mark

        print(
            f"Interruption timestamp: "
            f"{mark.timestamp}"
        )

        print(
            f"Interruption market price: "
            f"{mark.market_price_ticks / 4:,.2f}"
        )

    print(
        "Pending terminal liquidation: "
        f"{account.terminal_liquidation_pending}"
    )

    if result.financially_settled:

        trade = result.settled_trade

        print(
            f"Actual exit reason: "
            f"{trade.exit_reason.value}"
        )

        print(
            f"Actual exit price: "
            f"{trade.exit.price_ticks / 4:,.2f}"
        )

        print(
            f"Actual gross PnL: "
            f"{money(trade.gross_pnl_cents)}"
        )

        print(
            f"Actual commissions: "
            f"{money(trade.commission_cents)}"
        )

        print(
            f"Actual net PnL: "
            f"{money(trade.net_pnl_cents)}"
        )

        print(
            f"Final accounting: PASSED"
        )

        if result.liquidated:

            print(
                "Forced liquidation: SETTLED"
            )

        else:

            print(
                "Ordinary trade settlement: PASSED"
            )

    else:

        print(
            "Financial settlement: INCOMPLETE"
        )

        print(
            "Terminal liquidation remains pending"
        )



def main():

    config = build_config()

    with HistoricalDataset.open(
        threads=8
    ) as dataset:

        session = dataset.get_session(
            date(2025, 3, 19)
        )

        candles = session.history(
            BarInterval.SECOND_1
        )

        request = TradeRequest(
            submitted_at=(
                session.research_start

                + timedelta(hours=1)
            ),

            market_symbol=session.symbol,

            direction=TradeDirection.SHORT,

            quantity=6,

            stop_distance_ticks=100,

            target_distance_ticks=300
        )

        print("OPENQUANT HISTORICAL ACCOUNT REPLAY")
        print("=" * 72)

        print("Fictional account rules")
        print(f"Contract: {session.symbol}")
        print("Stop: 25 points")
        print("Target: 75 points")
        print("Quantity: 6 MNQ")
        print("Price proxy: True")

        for order in ExtremaOrder:

            trace = build_trade_equity_trace(
                request,

                config,

                candles,

                exit_deadline=session.research_end,

                extrema_order=order
            )

            for drawdown_type in (
                DrawdownType.STATIC,

                DrawdownType.TRAILING_EOD,

                DrawdownType.TRAILING_INTRADAY
            ):

                for distance in (500, 750, 1000):

                    lifecycle = build_lifecycle(
                        session.research_start,

                        drawdown_type=drawdown_type,

                        drawdown_amount=distance,
                        
                        strict=True
                    )

                    result = apply_trade_equity_trace(
                        lifecycle,
                        trace,
                        liquidate_on_breach=True
                    )

                    print("\n" + "-" * 72)

                    print(
                        f"{drawdown_type.value.upper()}"
                        f" | ${distance}"
                        f" | {order.value}"
                    )

                    print_account(
                        lifecycle,
                        result,
                        trace
                    )


if __name__ == "__main__":

    main()