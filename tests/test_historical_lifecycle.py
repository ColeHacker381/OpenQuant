import pytest

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from openquant.market import (
    NQ,
    MNQ,
    OHLCVBar,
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
    DailyLossRules,
    BreachAction,
    TradingRules,
    FeeRules,
    PayoutRules
)

from openquant.simulation.lifecycle import AccountLifecycle

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies,
    SessionTradingPolicy,
    StageSessionPolicies
)

from openquant.simulation.accounting import (
    assert_accounting_invariants
)

from openquant.execution import (
    ExecutionConfig,
    TradeDirection,
    IntrabarPolicy,
    RiskMode,
    ReplaySettings,
    HistoricalOpportunity,
    HistoricalTradingDay,
    HistoricalLifecycleRunner,
    HistoricalRunError,
    OpportunityStatus
)


START = datetime(
    2025, 1, 6, 14, 30,
    tzinfo=timezone.utc
)

SYMBOL = "NQH5"


# ==================================================
# Fixtures and helpers
# ==================================================

def bar(
    offset,
    *,
    start=START,
    opening=80_000,
    high=None,
    low=None,
    close=None
):

    close = opening if close is None else close

    high = (
        max(opening, close)
        if high is None
        else high
    )

    low = (
        min(opening, close)
        if low is None
        else low
    )

    return OHLCVBar(
        timestamp=start + timedelta(seconds=offset),

        symbol=SYMBOL,

        interval=BarInterval.SECOND_1,

        open_ticks=opening,

        high_ticks=high,

        low_ticks=low,

        close_ticks=close,

        volume=100
    )


def opportunity(
    offset=0,
    *,
    start=START,
    window="ny_am",
    during_news=False
):

    return HistoricalOpportunity(
        submitted_at=start + timedelta(seconds=offset),

        exit_deadline=start + timedelta(seconds=5),

        direction=TradeDirection.LONG,

        stop_distance_ticks=100,

        target_distance_ticks=152,

        window=window,

        during_news=during_news
    )


def day(
    *,
    start=START,
    candles=None,
    opportunities=None
):

    if candles is None:

        candles = (
            bar(
                0,
                start=start,
                high=80_153
            ),
        )

    if opportunities is None:

        opportunities = (
            opportunity(start=start),
        )

    return HistoricalTradingDay(
        trading_date=start.date(),

        market_symbol=SYMBOL,

        start=start,

        end=start + timedelta(seconds=5),

        candles=candles,

        opportunities=opportunities
    )


def revision(
    *,
    evaluation_target=1500,

    drawdown_amount=1000,

    drawdown_type=DrawdownType.STATIC,

    daily_loss=None,

    trading=None
):

    drawdown = DrawdownRules(
        type=drawdown_type,

        amount=drawdown_amount,

        reference=BalanceReference.EQUITY,

        breach_reference=BalanceReference.EQUITY,

        breach_on_equal=True
    )

    return FirmRevision(
        firm=PropFirm(
            name="Historical Lifecycle Test",

            ruleset=Ruleset(
                account_name="Test 25K",

                account_size=25_000,

                evaluation=EvaluationRules(
                    profit_target=evaluation_target,

                    drawdown=drawdown,

                    fees=FeeRules(purchase=100),

                    minimum_trading_days=1,

                    daily_loss=daily_loss,

                    trading=trading
                ),

                funded=FundedRules(
                    drawdown=drawdown,

                    fees=FeeRules(activation=50),

                    payout=PayoutRules(
                        profit_split=0.9,

                        minimum_amount=25,

                        maximum_amount=50,

                        minimum_trading_days=1,

                        minimum_profitable_days=1,

                        profitable_day_threshold=1
                    ),

                    daily_loss=daily_loss,

                    trading=trading
                ),

                rules_verified=False
            )
        ),

        metadata=RevisionMetadata()
    )


def account(**changes):

    return AccountLifecycle.purchase(
        account_id="historical_test",

        revision=revision(**changes),

        timestamp=START,

        require_verified=False,

        strict=True
    )


@pytest.fixture
def config():

    return ExecutionConfig(
        market_instrument=NQ,

        execution_instrument=MNQ,

        allow_price_proxy=True
    )


@pytest.fixture
def runner(config):

    return HistoricalLifecycleRunner(
        execution_config=config,

        risk_policies=StageRiskPolicies(
            evaluation=FixedRiskPolicy(5000),

            funded=FixedRiskPolicy(5000),

            live=FixedRiskPolicy(5000)
        )
    )


# ==================================================
# Opportunity and trading day validation
# ==================================================

def test_opportunity_bracket():

    signal = opportunity()

    assert signal.stop_distance_ticks == 100

    assert signal.target_distance_ticks == 152

    assert signal.window == "ny_am"


def test_invalid_opportunity_deadline():

    with pytest.raises(ValueError):

        replace(
            opportunity(),

            exit_deadline=START
        )


def test_invalid_opportunity_stop():

    with pytest.raises(ValueError):

        replace(
            opportunity(),

            stop_distance_ticks=0
        )


def test_naive_opportunity_timestamp():

    with pytest.raises(ValueError):

        replace(
            opportunity(),

            submitted_at=START.replace(tzinfo=None)
        )


def test_candle_outside_day_rejected():

    with pytest.raises(
        ValueError,
        match="outside trading day"
    ):

        day(candles=(bar(5),))


def test_opportunity_outside_day_rejected():

    with pytest.raises(ValueError):

        day(
            opportunities=(
                replace(
                    opportunity(),

                    exit_deadline=START + timedelta(
                        seconds=10
                    )
                ),
            )
        )


def test_unordered_opportunities_rejected():

    with pytest.raises(
        ValueError,
        match="chronological"
    ):

        day(
            opportunities=(
                opportunity(2),

                opportunity(1)
            )
        )


def test_wrong_contract_rejected():

    with pytest.raises(ValueError):

        day(
            candles=(
                replace(
                    bar(0),
                    symbol="NQM5"
                ),
            )
        )


# ==================================================
# Ordinary historical settlement
# ==================================================

def test_single_historical_day(runner):

    lifecycle = account()

    result = runner.run(
        lifecycle,
        (day(),)
    )

    assert len(result.days) == 1

    assert result.opportunity_count == 1

    assert result.executed_count == 1

    assert result.trading_pnl_cents == 7600

    assert lifecycle.account.balance_cents == (
        2_507_600
    )

    assert lifecycle.account.trade_count == 1

    assert lifecycle.account.unrealized_pnl_cents == 0

    assert result.days[0].session_completed

    assert not lifecycle.account.has_active_session

    assert_accounting_invariants(
        lifecycle.account
    )


def test_losing_historical_trade(runner):

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(
                    bar(0, low=79_900),
                )
            ),
        )
    )

    assert result.executed_count == 1

    assert result.trading_pnl_cents == -5000

    assert lifecycle.account.balance_cents == (
        2_495_000
    )


def test_no_signals(runner):

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (
            day(opportunities=()),
        )
    )

    assert result.executed_count == 0

    assert result.trading_pnl_cents == 0

    assert lifecycle.account.trade_count == 0

    assert result.days[0].session_completed


# ==================================================
# Account availability and opportunity scheduling
# ==================================================

def test_overlapping_opportunity_skipped(runner):

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(
                    bar(0),

                    bar(2, high=80_153)
                ),

                opportunities=(
                    opportunity(0),

                    opportunity(1)
                )
            ),
        )
    )

    first, second = result.days[0].opportunities

    assert first.status is OpportunityStatus.EXECUTED

    assert second.status is OpportunityStatus.POSITION_BUSY

    assert result.executed_count == 1


def test_account_available_after_exit(runner):

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(
                    bar(0, high=80_153),

                    bar(1, high=80_153)
                ),

                opportunities=(
                    opportunity(0),

                    opportunity(1)
                )
            ),
        )
    )

    assert result.executed_count == 2

    assert result.trading_pnl_cents == 15_200


def test_no_entry_does_not_create_trade(runner):

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (
            day(candles=()),
        )
    )

    assert result.executed_count == 0

    assert result.days[0].opportunities[0].status is (
        OpportunityStatus.NO_ENTRY
    )


def test_pending_entry_blocks_overlapping_signal(runner):

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(),

                opportunities=(
                    opportunity(0),

                    opportunity(1)
                )
            ),
        )
    )

    first, second = result.days[0].opportunities

    assert first.status is OpportunityStatus.NO_ENTRY

    assert second.status is OpportunityStatus.POSITION_BUSY


def test_entry_timeout(runner):

    runner = replace(
        runner,

        replay_settings=ReplaySettings(
            maximum_entry_delay_seconds=1
        )
    )

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(
                    bar(3, high=80_153),
                )
            ),
        )
    )

    assert result.executed_count == 0

    assert result.days[0].opportunities[0].status is (
        OpportunityStatus.ENTRY_TIMEOUT
    )


# ==================================================
# Risk and authorization
# ==================================================

def test_insufficient_risk_budget(runner):

    runner = replace(
        runner,

        risk_policies=StageRiskPolicies(
            evaluation=FixedRiskPolicy(4999),

            funded=FixedRiskPolicy(4999),

            live=FixedRiskPolicy(4999)
        )
    )

    lifecycle = account()

    result = runner.run(
        lifecycle,
        (day(),)
    )

    assert result.executed_count == 0

    assert result.days[0].opportunities[0].status is (
        OpportunityStatus.INSUFFICIENT_RISK
    )


def test_exact_drawdown_boundary_blocks_entry(runner):

    lifecycle = account(
        drawdown_amount=50
    )

    result = runner.run(
        lifecycle,
        (day(),)
    )

    # The modeled stop equals the remaining
    # drawdown distance. One-cent reserve applies.

    assert result.executed_count == 0

    assert result.days[0].opportunities[0].status is (
        OpportunityStatus.INSUFFICIENT_RISK
    )


def test_firm_contract_limit(runner):

    runner = replace(
        runner,

        risk_policies=StageRiskPolicies(
            evaluation=FixedRiskPolicy(30_000),

            funded=FixedRiskPolicy(30_000),

            live=FixedRiskPolicy(30_000)
        )
    )

    lifecycle = account(
        trading=TradingRules(
            max_micro_contracts=2
        )
    )

    result = runner.run(
        lifecycle,
        (day(),)
    )

    execution = result.days[0].opportunities[0]

    assert execution.sizing.quantity == 2

    assert result.trading_pnl_cents == 15_200


def test_news_restriction(runner):

    lifecycle = account(
        trading=TradingRules(
            allow_news=False
        )
    )

    result = runner.run(
        lifecycle,

        (
            day(
                opportunities=(
                    opportunity(during_news=True),
                )
            ),
        )
    )

    assert result.executed_count == 0

    assert result.days[0].opportunities[0].status is (
        OpportunityStatus.AUTHORIZATION_REJECTED
    )


# ==================================================
# Shared accounting across strategy windows
# ==================================================

def test_trade_limit_shared_across_windows(runner):

    runner = replace(
        runner,

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=1
            )
        )
    )

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(
                    bar(0, high=80_153),

                    bar(2, high=80_153)
                ),

                opportunities=(
                    opportunity(0, window="asia"),

                    opportunity(2, window="london")
                )
            ),
        )
    )

    first, second = result.days[0].opportunities

    assert first.status is OpportunityStatus.EXECUTED

    assert second.status is OpportunityStatus.SESSION_POLICY

    assert lifecycle.account.trade_count == 1

    assert lifecycle.account.trading_days == 1


def test_daily_lock_shared_across_windows(runner):

    lifecycle = account(
        daily_loss=DailyLossRules(
            amount=60,

            action=BreachAction.LOCK_SESSION,

            reference=BalanceReference.EQUITY
        )
    )

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(
                    bar(0),

                    bar(1, opening=79_860),

                    bar(3, high=80_153)
                ),

                opportunities=(
                    opportunity(0, window="asia"),

                    opportunity(3, window="ny_am")
                )
            ),
        )
    )

    first, second = result.days[0].opportunities

    # Stop gaps beyond intended $50 risk.
    assert first.net_pnl_cents == -7000

    assert second.status is OpportunityStatus.SESSION_LOCKED

    assert lifecycle.account.trade_count == 1

    assert lifecycle.account.is_active


def test_next_day_resets_daily_lock(runner):

    lifecycle = account(
        daily_loss=DailyLossRules(
            amount=60,

            action=BreachAction.LOCK_SESSION,

            reference=BalanceReference.EQUITY
        )
    )

    next_day = START + timedelta(days=1)

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(
                    bar(0),

                    bar(1, opening=79_860)
                )
            ),

            day(start=next_day)
        )
    )

    assert len(result.days) == 2

    assert result.executed_count == 2

    assert result.days[1].trading_pnl_cents == 7600


# ==================================================
# Evaluation, funding and payout lifecycle
# ==================================================

def test_evaluation_passes_without_immediate_activation(
    runner
):

    lifecycle = account(
        evaluation_target=50
    )

    result = runner.run(
        lifecycle,
        (day(),)
    )

    assert result.executed_count == 1

    assert lifecycle.account.status.value == (
        "awaiting_activation"
    )

    assert lifecycle.account.stage.value == "evaluation"

    assert lifecycle.account.total_cash_expenses_cents == (
        10_000
    )


def test_complete_evaluation_funding_payout(runner):

    lifecycle = account(
        evaluation_target=50
    )

    result = runner.run(
        lifecycle,

        (
            day(),

            day(
                start=START + timedelta(days=1)
            )
        )
    )

    assert len(result.days) == 2

    assert result.executed_count == 2

    assert result.trading_pnl_cents == 15_200

    assert result.days[0].status_after == (
        "awaiting_activation"
    )

    assert result.days[1].stage_before == "funded"

    account_state = lifecycle.account

    assert account_state.stage.value == "funded"

    assert account_state.is_active

    assert account_state.lifetime_trade_count == 2

    assert account_state.lifetime_payout_count == 1

    assert (
        account_state.lifetime_trader_payouts_cents
        == 4500
    )

    assert (
        account_state.total_cash_expenses_cents
        == 15_000
    )

    assert account_state.net_cash_flow_cents == (
        -10_500
    )

    assert account_state.balance_cents == 2_502_600

    assert account_state.unrealized_pnl_cents == 0

    assert_accounting_invariants(account_state)


def test_auto_activation_disabled(runner):

    runner = replace(
        runner,
        auto_activate=False
    )

    lifecycle = account(
        evaluation_target=50
    )

    result = runner.run(
        lifecycle,

        (
            day(),

            day(
                start=START + timedelta(days=1)
            )
        )
    )

    assert len(result.days) == 1

    assert lifecycle.account.stage.value == "evaluation"

    assert lifecycle.account.status.value == (
        "awaiting_activation"
    )

    assert (
        lifecycle.account.total_cash_expenses_cents
        == 10_000
    )


def test_stage_specific_risk_policy(runner):

    runner = replace(
        runner,

        risk_policies=StageRiskPolicies(
            evaluation=FixedRiskPolicy(5000),

            funded=FixedRiskPolicy(10_000),

            live=FixedRiskPolicy(5000)
        )
    )

    lifecycle = account(
        evaluation_target=50
    )

    result = runner.run(
        lifecycle,

        (
            day(),

            day(
                start=START + timedelta(days=1)
            )
        )
    )

    evaluation = result.days[0].opportunities[0]

    funded = result.days[1].opportunities[0]

    assert evaluation.sizing.quantity == 1

    assert funded.sizing.quantity == 2

    assert result.trading_pnl_cents == 22_800


# ==================================================
# Forced liquidation integration
# ==================================================

def test_liquidation_terminates_lifecycle(runner):

    lifecycle = account(
        drawdown_amount=75,

        drawdown_type=DrawdownType.TRAILING_INTRADAY
    )

    result = runner.run(
        lifecycle,

        (
            day(
                candles=(
                    bar(
                        0,

                        high=80_120,

                        low=79_960,

                        close=80_100
                    ),

                    bar(
                        1,

                        opening=80_100,

                        high=80_153
                    )
                )
            ),

            day(
                start=START + timedelta(days=1)
            )
        )
    )

    assert len(result.days) == 1

    assert result.executed_count == 1

    execution = result.days[0].opportunities[0].execution

    assert execution.liquidated

    assert result.trading_pnl_cents == -2000

    assert lifecycle.account.status.value == "terminated"

    assert lifecycle.account.unrealized_pnl_cents == 0

    assert not lifecycle.account.terminal_liquidation_pending

    assert lifecycle.account.lifetime_trade_count == 1

    assert lifecycle.account.net_cash_flow_cents == -10_000


# ==================================================
# Fail-fast behavior
# ==================================================

def test_missing_terminal_candle_aborts_run(runner):

    lifecycle = account()

    with pytest.raises(
        HistoricalRunError,
        match="open_at_deadline"
    ):

        runner.run(
            lifecycle,

            (
                day(candles=(bar(0),)),
            )
        )

    assert lifecycle.account.trade_count == 0


def test_unresolved_intrabar_aborts_run(runner):

    runner = replace(
        runner,

        execution_config=replace(
            runner.execution_config,

            intrabar_policy=IntrabarPolicy.UNRESOLVED
        )
    )

    lifecycle = account()

    with pytest.raises(
        HistoricalRunError,
        match="ambiguous"
    ):

        runner.run(
            lifecycle,

            (
                day(
                    candles=(
                        bar(
                            0,

                            high=80_153,

                            low=79_900
                        ),
                    )
                ),
            )
        )


def test_duplicate_trading_date_rejected(runner):

    lifecycle = account()

    with pytest.raises(
        HistoricalRunError,
        match="chronological"
    ):

        runner.run(
            lifecycle,

            (day(), day())
        )


def test_out_of_order_days_rejected(runner):

    lifecycle = account()

    with pytest.raises(
        HistoricalRunError,
        match="chronological"
    ):

        runner.run(
            lifecycle,

            (
                day(
                    start=START + timedelta(days=1)
                ),

                day()
            )
        )