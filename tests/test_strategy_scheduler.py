import pytest

from dataclasses import replace

from datetime import (
    datetime,
    timedelta,
    time,
    timezone
)

from openquant.market import (
    NQ,
    MNQ,
    OHLCVBar,
    BarInterval
)

from openquant.market.windows import (
    StrategyWindowSpec,
    resolve_schedule,
    extract_window_history
)

from openquant.execution import (
    ExecutionConfig,
    FillReason,
    TradeDirection,
    OpportunityStatus,
    IncrementalStatus,
    IncrementalExecutionError
)

from openquant.strategy import (
    SignalIntent,
    CausalTradingDay,
    CausalLifecycleRunner
)

from openquant.propfirm.ruleset import (
    DrawdownRules,
    DrawdownType,
    BalanceReference,
    DailyLossRules,
    BreachAction,
    PayoutRules
)

from openquant.simulation.lifecycle import (
    AccountLifecycle
)

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies,
    SessionTradingPolicy,
    StageSessionPolicies
)

from openquant.simulation.accounting import (
    assert_accounting_invariants
)

from scripts.demo_historical_lifecycle import (
    build_revision
)


START = datetime(
    2025, 1, 7, 14, 30,
    tzinfo=timezone.utc
)

SYMBOL = "NQH5"


# ==================================================
# Market data helpers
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


def make_day(
    candles,
    *,
    start=START,
    specs=None
):

    if specs is None:

        specs = (
            StrategyWindowSpec(
                name="test",

                opening_time=time(9, 30),

                duration_minutes=3
            ),
        )

    windows = resolve_schedule(
        start.date(),
        specs
    )

    candles = tuple(candles)

    histories = tuple(
        extract_window_history(
            window,
            SYMBOL,
            candles
        )

        for window in windows
    )

    return CausalTradingDay(
        trading_date=start.date(),

        market_symbol=SYMBOL,

        start=start,

        end=windows[-1].end,

        candles=candles,

        opportunities=(),

        windows=histories
    )


def two_window_specs():

    return (
        StrategyWindowSpec(
            name="first",

            opening_time=time(9, 30),

            duration_minutes=2
        ),

        StrategyWindowSpec(
            name="second",

            opening_time=time(9, 32),

            duration_minutes=2
        )
    )


# ==================================================
# Strategy fixture
# ==================================================

class RecordingStrategy:

    def __init__(self):

        self.callbacks = []

        self.decisions = []

        self.feedback = []

    def on_window_start(self, window):

        self.direction = TradeDirection.LONG

        self.callbacks.append(
            ("start", window.start)
        )

    def on_bar(self, snapshot, account):

        self.callbacks.append(
            ("decision", snapshot.as_of)
        )

        self.decisions.append(
            (snapshot, account, self.direction)
        )

        return SignalIntent(
            direction=self.direction,

            stop_distance_ticks=100,

            target_distance_ticks=152
        )

    def on_execution(self, feedback):

        self.callbacks.append(
            ("feedback", feedback.finished_at)
        )

        self.feedback.append(feedback)

        if feedback.losing:

            self.direction = (
                TradeDirection.SHORT

                if self.direction is TradeDirection.LONG

                else TradeDirection.LONG
            )

    def on_window_end(self, window):

        self.callbacks.append(
            ("end", window.end)
        )


# ==================================================
# Financial helpers
# ==================================================

def account(
    *,
    strict=True,
    evaluation_target=1500,
    drawdown_amount=1000,
    drawdown_type=DrawdownType.STATIC,
    daily_loss=None
):

    original = build_revision()

    rules = original.firm.ruleset

    drawdown = DrawdownRules(
        type=drawdown_type,

        amount=drawdown_amount,

        reference=BalanceReference.EQUITY,

        breach_reference=BalanceReference.EQUITY,

        breach_on_equal=True
    )

    evaluation = replace(
        rules.evaluation,

        profit_target=evaluation_target,

        minimum_trading_days=1,

        consistency=None,

        drawdown=drawdown,

        daily_loss=daily_loss
    )

    funded = replace(
        rules.funded,

        drawdown=drawdown,

        daily_loss=daily_loss,

        payout=PayoutRules(
            profit_split=0.9,

            minimum_amount=25,

            maximum_amount=50,

            minimum_trading_days=1,

            minimum_profitable_days=1,

            profitable_day_threshold=1
        )
    )

    revision = replace(
        original,

        firm=replace(
            original.firm,

            ruleset=replace(
                rules,

                evaluation=evaluation,

                funded=funded
            )
        )
    )

    return AccountLifecycle.purchase(
        account_id="causal_test",

        revision=revision,

        timestamp=START,

        require_verified=False,

        strict=strict
    )


def make_runner(**changes):

    strategies = []

    def factory():

        strategy = RecordingStrategy()

        strategies.append(strategy)

        return strategy

    risk = FixedRiskPolicy(5000)

    arguments = {
        "execution_config": ExecutionConfig(
            market_instrument=NQ,

            execution_instrument=MNQ,

            allow_price_proxy=True
        ),

        "risk_policies": StageRiskPolicies(
            evaluation=risk,

            funded=risk,

            live=risk
        ),

        "strategy_factory": factory
    }

    arguments.update(changes)

    return (
        CausalLifecycleRunner(**arguments),

        strategies
    )


@pytest.fixture
def reversal_candles():

    return (
        bar(0),

        bar(59),

        # First strategy decision at t=60.
        # Long order fills at t=60.

        bar(60),

        # Stop triggers at the final second
        # of the next completed minute.

        bar(119, low=79_900),

        # Second decision at t=120 sees
        # the loss and submits a short.

        bar(120, low=79_847)
    )


# ==================================================
# Causal loss feedback
# ==================================================

def test_loss_causes_direction_reversal(
    reversal_candles
):

    runner, strategies = make_runner()

    lifecycle = account()

    result = runner.run(
        lifecycle,

        (make_day(reversal_candles),)
    )

    first, second = result.days[0].opportunities

    assert first.opportunity.direction is (
        TradeDirection.LONG
    )

    assert second.opportunity.direction is (
        TradeDirection.SHORT
    )

    assert first.net_pnl_cents == -5000

    assert second.net_pnl_cents == 7600

    assert result.trading_pnl_cents == 2600

    assert result.executed_count == 2

    assert len(strategies[0].feedback) == 2

    assert lifecycle.account.balance_cents == (
        2_502_600
    )

    assert_accounting_invariants(
        lifecycle.account
    )


def test_feedback_precedes_same_timestamp_decision(
    reversal_candles
):

    runner, strategies = make_runner()

    runner.run(
        account(),

        (make_day(reversal_candles),)
    )

    strategy = strategies[0]

    timestamp = START + timedelta(seconds=120)

    feedback_index = strategy.callbacks.index(
        ("feedback", timestamp)
    )

    decision_index = strategy.callbacks.index(
        ("decision", timestamp)
    )

    assert feedback_index < decision_index


def test_account_view_contains_actual_previous_loss(
    reversal_candles
):

    runner, strategies = make_runner()

    runner.run(
        account(),

        (make_day(reversal_candles),)
    )

    _, first_view, _ = strategies[0].decisions[0]

    _, second_view, _ = strategies[0].decisions[1]

    assert first_view.session_trade_count == 0

    assert first_view.session_pnl_cents == 0

    assert second_view.session_trade_count == 1

    assert second_view.session_pnl_cents == -5000

    assert second_view.available


def test_future_prices_do_not_change_prior_decision(
    reversal_candles
):

    original_runner, original_strategies = make_runner()

    changed_runner, changed_strategies = make_runner()

    original = original_runner.run(
        account(),

        (make_day(reversal_candles),)
    )

    changed_candles = (
        *reversal_candles[:-1],

        bar(120, high=80_100)
    )

    changed = changed_runner.run(
        account(),

        (make_day(changed_candles),)
    )

    original_strategy = original_strategies[0]

    changed_strategy = changed_strategies[0]

    # Both decisions occur before the modified
    # candle becomes available.

    assert (
        original_strategy.decisions
        == changed_strategy.decisions
    )

    assert (
        original_strategy.feedback[0]
        == changed_strategy.feedback[0]
    )

    assert original.trading_pnl_cents == 2600

    assert changed.trading_pnl_cents == -10_000


# ==================================================
# Account availability
# ==================================================

def test_open_position_blocks_new_signal():

    runner, strategies = make_runner()

    result = runner.run(
        account(),

        (
            make_day(
                (
                    bar(0),

                    bar(59),

                    bar(60),

                    bar(119),

                    bar(179, high=80_153)
                )
            ),
        )
    )

    first, second = result.days[0].opportunities

    assert first.status is OpportunityStatus.EXECUTED

    assert second.status is OpportunityStatus.POSITION_BUSY

    assert result.executed_count == 1

    _, view, _ = strategies[0].decisions[1]

    assert view.execution_status is IncrementalStatus.OPEN

    assert not view.available


def test_timeout_does_not_reverse_direction():

    runner, strategies = make_runner()

    result = runner.run(
        account(),

        (
            make_day(
                (
                    bar(0),

                    bar(59),

                    # No eligible entry after the
                    # first decision at t=60.

                    bar(119),

                    # Second decision at t=120.

                    bar(120, high=80_153)
                )
            ),
        )
    )

    first, second = result.days[0].opportunities

    assert first.status is OpportunityStatus.ENTRY_TIMEOUT

    assert second.status is OpportunityStatus.EXECUTED

    assert second.opportunity.direction is (
        TradeDirection.LONG
    )

    feedback = strategies[0].feedback[0]

    assert feedback.net_pnl_cents is None

    assert not feedback.losing

    assert feedback.finished_at == (
        START + timedelta(seconds=71)
    )


def test_insufficient_risk_is_not_trade_feedback():

    risk = FixedRiskPolicy(4999)

    runner, strategies = make_runner(
        risk_policies=StageRiskPolicies(
            evaluation=risk,

            funded=risk,

            live=risk
        )
    )

    result = runner.run(
        account(),

        (
            make_day(
                (
                    bar(0),

                    bar(59),

                    bar(60),

                    bar(119)
                )
            ),
        )
    )

    assert result.executed_count == 0

    assert all(
        item.status is OpportunityStatus.INSUFFICIENT_RISK

        for item in result.days[0].opportunities
    )

    assert strategies[0].feedback == []

    assert all(
        direction is TradeDirection.LONG

        for _, _, direction in strategies[0].decisions
    )


# ==================================================
# Scheduled early flattening
# ==================================================

def test_flatten_uses_first_observed_open():

    runner, _ = make_runner(
        flatten_lead_seconds=30
    )

    result = runner.run(
        account(),

        (
            make_day(
                (
                    bar(0),

                    bar(59),

                    bar(60),

                    bar(119),

                    # Flatten order becomes eligible
                    # at t=150. First observation is
                    # one second later.

                    bar(
                        151,

                        opening=80_020,

                        high=80_200,

                        low=79_800
                    )
                )
            ),
        )
    )

    first = result.days[0].opportunities[0]

    trade = first.execution.settled_trade

    assert trade.exit_reason is FillReason.SESSION_END

    assert trade.exit.price_ticks == 80_020

    assert trade.exit.bar_timestamp == (
        START + timedelta(seconds=151)
    )

    assert trade.net_pnl_cents == 1000


def test_pending_order_cannot_fill_after_flatten():

    specs = (
        StrategyWindowSpec(
            name="short_window",

            opening_time=time(9, 30),

            duration_minutes=2
        ),
    )

    runner, strategies = make_runner(
        flatten_lead_seconds=59
    )

    result = runner.run(
        account(),

        (
            make_day(
                (
                    bar(0),

                    bar(59),

                    # Signal at t=60, but the
                    # first observation occurs
                    # at the flatten time t=61.

                    bar(61, high=80_200)
                ),

                specs=specs
            ),
        )
    )

    assert result.executed_count == 0

    item = result.days[0].opportunities[0]

    assert item.status is OpportunityStatus.NO_ENTRY

    assert strategies[0].feedback[0].trade is None


def test_strict_cutoff_remains_default():

    runner, _ = make_runner()

    result = runner.run(
        account(),

        (
            make_day(
                (
                    bar(0),

                    bar(59),

                    bar(60),

                    bar(179, close=80_020)
                )
            ),
        )
    )

    trade = (
        result.days[0]
        .opportunities[0]
        .execution
        .settled_trade
    )

    assert trade.exit_reason is FillReason.SESSION_END

    assert trade.exit.available_at == (
        START + timedelta(minutes=3)
    )


def test_missing_flatten_observation_is_unresolved():

    runner, _ = make_runner(
        flatten_lead_seconds=30
    )

    with pytest.raises(
        IncrementalExecutionError,

        match="terminal candle"
    ):

        runner.run(
            account(),

            (
                make_day(
                    (
                        bar(0),

                        bar(59),

                        bar(60)
                    )
                ),
            )
        )


# ==================================================
# Shared accounting across windows
# ==================================================

def test_daily_trade_limit_shared_between_windows():

    runner, strategies = make_runner(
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
            make_day(
                (
                    bar(0),

                    bar(59),

                    bar(60, high=80_153),

                    bar(120),

                    bar(179),

                    bar(180, high=80_153)
                ),

                specs=two_window_specs()
            ),
        )
    )

    first, second = result.days[0].opportunities

    assert first.status is OpportunityStatus.EXECUTED

    assert second.status is OpportunityStatus.SESSION_POLICY

    assert first.opportunity.window == "first"

    assert second.opportunity.window == "second"

    assert len(strategies) == 2

    assert lifecycle.account.trade_count == 1

    assert lifecycle.account.trading_days == 1

    _, view, _ = strategies[1].decisions[0]

    assert view.session_trade_count == 1


def test_daily_loss_lock_shared_between_windows():

    runner, _ = make_runner()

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
            make_day(
                (
                    bar(0),

                    bar(59),

                    bar(60),

                    # Adverse gap beyond planned stop.

                    bar(61, opening=79_860),

                    bar(120),

                    bar(179),

                    bar(180, high=80_153)
                ),

                specs=two_window_specs()
            ),
        )
    )

    first, second = result.days[0].opportunities

    assert first.net_pnl_cents == -7000

    assert second.status is OpportunityStatus.SESSION_LOCKED

    assert result.executed_count == 1

    assert lifecycle.account.is_active


# ==================================================
# Account liquidation
# ==================================================

def test_liquidation_stops_future_strategy_decisions():

    runner, strategies = make_runner()

    lifecycle = account(
        drawdown_amount=75,

        drawdown_type=DrawdownType.TRAILING_INTRADAY
    )

    result = runner.run(
        lifecycle,

        (
            make_day(
                (
                    bar(0),

                    bar(59),

                    bar(
                        60,

                        high=80_120,

                        low=79_960,

                        close=80_100
                    ),

                    bar(119),

                    bar(120, high=80_153)
                )
            ),
        )
    )

    assert result.executed_count == 1

    assert result.trading_pnl_cents == -2000

    assert not lifecycle.account.is_active

    assert lifecycle.account.unrealized_pnl_cents == 0

    assert not lifecycle.account.terminal_liquidation_pending

    assert len(strategies[0].decisions) == 1

    feedback = strategies[0].feedback[0]

    assert feedback.liquidated

    assert feedback.net_pnl_cents == -2000


# ==================================================
# Complete financial lifecycle
# ==================================================

def test_causal_funding_and_payout():

    runner, _ = make_runner()

    lifecycle = account(
        evaluation_target=50
    )

    tomorrow = START + timedelta(days=1)

    spec = (
        StrategyWindowSpec(
            name="test",

            opening_time=time(9, 30),

            duration_minutes=2
        ),
    )

    first = make_day(
        (
            bar(0),

            bar(59),

            bar(60, high=80_153)
        ),

        specs=spec
    )

    second = make_day(
        (
            bar(0, start=tomorrow),

            bar(59, start=tomorrow),

            bar(
                60,

                start=tomorrow,

                high=80_153
            )
        ),

        start=tomorrow,

        specs=spec
    )

    result = runner.run(
        lifecycle,

        (first, second)
    )

    state = lifecycle.account

    assert result.executed_count == 2

    assert result.trading_pnl_cents == 15_200

    assert result.days[0].status_after == (
        "awaiting_activation"
    )

    assert state.stage.value == "funded"

    assert state.lifetime_payout_count == 1

    assert state.lifetime_trader_payouts_cents == 4500

    assert state.total_cash_expenses_cents == 15_000

    assert state.net_cash_flow_cents == -10_500

    assert state.lifetime_trade_count == 2

    assert state.unrealized_pnl_cents == 0

    assert_accounting_invariants(state)


# ==================================================
# Strict versus fast financial equivalence
# ==================================================

def test_strict_and_fast_match(reversal_candles):

    strict_runner, _ = make_runner()

    fast_runner, _ = make_runner()

    strict_account = account(strict=True)

    fast_account = account(strict=False)

    trading_day = make_day(reversal_candles)

    strict = strict_runner.run(
        strict_account,

        (trading_day,)
    )

    fast = fast_runner.run(
        fast_account,

        (trading_day,)
    )

    assert strict == fast

    assert (
        strict_account.account.balance_cents

        == fast_account.account.balance_cents
    )

    assert (
        strict_account.account.net_cash_flow_cents

        == fast_account.account.net_cash_flow_cents
    )