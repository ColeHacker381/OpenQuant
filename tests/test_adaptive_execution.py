import pytest

from dataclasses import replace
from datetime import date, timedelta
from fractions import Fraction

from openquant.market import (
    NQ,
    MNQ,
    BarInterval,
    OHLCVBar
)

from openquant.market.windows import (
    NY_AM,
    extract_window_history
)

from openquant.execution import (
    ExecutionConfig,
    ExecutionCosts,
    TradeDirection,
    TradeRequest,
    AnchoredTarget,
    EntryRejection,
    IncrementalExecution,
    IncrementalStatus,
    OpportunityStatus,
    ReplayStatus,
    FillReason,
    replay_trade
)

from openquant.propfirm.ruleset import DrawdownType

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies
)

from openquant.strategy import (
    MarketSnapshot,
    CausalLifecycleRunner
)

from openquant.strategy.fpt import (
    FPT_UPDATED,
    BRACKET_FIXED,
    BRACKET_ADAPTIVE,
    FPTStrategy,
    detect_setup,
    plan_bracket,
    resolve_bracket,
    intent_from_plan
)

from scripts.demo_account_replay import build_lifecycle


DATE = date(2025, 3, 19)

WINDOW = NY_AM.resolve(DATE)

START = WINDOW.start

SYMBOL = "NQM5"

BASE = 80_000


# ==================================================
# Helpers
# ==================================================

def bar(
    offset,
    opening=BASE,
    *,
    high=None,
    low=None,
    close=None
):

    close = opening if close is None else close

    return OHLCVBar(
        timestamp=START + timedelta(seconds=offset),

        symbol=SYMBOL,

        interval=BarInterval.SECOND_1,

        open_ticks=opening,

        high_ticks=(
            max(opening, close)
            if high is None else high
        ),

        low_ticks=(
            min(opening, close)
            if low is None else low
        ),

        close_ticks=close,

        volume=100
    )


def minute_bar(minute, opening, close):

    return OHLCVBar(
        timestamp=START + timedelta(minutes=minute),

        symbol=SYMBOL,

        interval=BarInterval.MINUTE_1,

        open_ticks=opening,

        high_ticks=max(opening, close),

        low_ticks=min(opening, close),

        close_ticks=close,

        volume=100
    )


def account():

    return build_lifecycle(
        START,

        drawdown_type=DrawdownType.STATIC,

        drawdown_amount=1000
    )


@pytest.fixture
def config():

    return ExecutionConfig(
        market_instrument=NQ,

        execution_instrument=MNQ,

        allow_price_proxy=True
    )


def make_request(
    direction=TradeDirection.LONG,
    **changes
):

    request = TradeRequest(
        submitted_at=START,

        market_symbol=SYMBOL,

        direction=direction,

        quantity=1,

        stop_distance_ticks=100,

        target_distance_ticks=152,

        anchored_target=AnchoredTarget(
            price_ticks=BASE + direction.sign * 152
        )
    )

    return replace(request, **changes)


def make_engine(
    config,
    trade_request,
    lifecycle=None,
    **changes
):

    if lifecycle is None:
        lifecycle = account()

    return IncrementalExecution(
        lifecycle,

        trade_request,

        config,

        exit_deadline=START + timedelta(seconds=5),

        **changes
    )


# ==================================================
# Backward compatibility
# ==================================================

def test_fixed_target_remains_fill_relative(config):

    request = make_request(
        anchored_target=None
    )

    engine = make_engine(config, request)

    engine.on_bar(
        bar(0, BASE + 20)
    )

    assert engine.is_open

    assert engine.position.target_price_ticks == (
        BASE + 20 + 152
    )

    assert engine.position.reward_risk == Fraction(
        38, 25
    )


# ==================================================
# Long and short anchored geometry
# ==================================================

@pytest.mark.parametrize(
    "direction",
    tuple(TradeDirection)
)
def test_anchored_target_does_not_shift(
    config, direction
):

    request = make_request(direction)

    engine = make_engine(config, request)

    price = BASE + direction.sign * 20

    engine.on_bar(bar(0, price))

    position = engine.position

    assert engine.is_open

    assert position.target_price_ticks == (
        request.anchored_target.price_ticks
    )

    assert position.target_distance_ticks == 132

    assert position.planned_reward_risk == Fraction(
        38, 25
    )

    assert position.reward_risk == Fraction(
        33, 25
    )


@pytest.mark.parametrize(
    "direction",
    tuple(TradeDirection)
)
def test_anchored_take_profit_matches_replay(
    config, direction
):

    request = make_request(direction)

    entry = BASE + direction.sign * 20

    trigger = BASE + direction.sign * 153

    candles = (
        bar(0, entry),

        bar(
            1,

            entry,

            high=max(entry, trigger),

            low=min(entry, trigger)
        )
    )

    engine = make_engine(config, request)

    for candle in candles:
        engine.on_bar(candle)

    reference = replay_trade(
        request,

        config,

        candles,

        exit_deadline=START + timedelta(seconds=5)
    )

    assert engine.status is IncrementalStatus.SETTLED

    assert reference.status is ReplayStatus.CLOSED

    assert engine.trade.exit_reason is (
        FillReason.TAKE_PROFIT
    )

    assert engine.trade == reference.trade

    assert engine.trade.net_pnl_cents == 6600


# ==================================================
# Entry rejection
# ==================================================

@pytest.mark.parametrize(
    "direction",
    tuple(TradeDirection)
)
@pytest.mark.parametrize("overshoot", (0, 1, 20))
def test_target_already_reached(
    config, direction, overshoot
):

    request = make_request(direction)

    price = (
        request.anchored_target.price_ticks

        + direction.sign * overshoot
    )

    engine = make_engine(config, request)

    engine.on_bar(bar(0, price))

    assert engine.status is (
        IncrementalStatus.ENTRY_REJECTED
    )

    assert engine.entry_rejection is (
        EntryRejection.TARGET_REACHED
    )

    assert engine.position is None
    assert engine.trade is None

    assert engine.marks_processed == 0

    state = engine.lifecycle.account

    assert state.trade_count == 0

    assert state.commissions_cents == 0

    assert state.unrealized_pnl_cents == 0

    assert state.balance_cents == 2_500_000

    assert not state.terminal_liquidation_pending


def test_minimum_target_rejection(config):

    request = make_request(
        anchored_target=AnchoredTarget(
            BASE + 152,

            minimum_target_ticks=20
        )
    )

    engine = make_engine(config, request)

    engine.on_bar(
        bar(0, BASE + 133)
    )

    assert engine.entry_rejection is (
        EntryRejection.TARGET_TOO_SMALL
    )


def test_exact_minimum_target_accepted(config):

    request = make_request(
        anchored_target=AnchoredTarget(
            BASE + 152,

            minimum_target_ticks=20
        )
    )

    engine = make_engine(config, request)

    engine.on_bar(
        bar(0, BASE + 132)
    )

    assert engine.is_open

    assert engine.position.target_distance_ticks == 20


def test_minimum_rrr_rejection(config):

    request = make_request(
        anchored_target=AnchoredTarget(
            BASE + 152,

            minimum_reward_risk_bps=15_000
        )
    )

    engine = make_engine(config, request)

    engine.on_bar(
        bar(0, BASE + 3)
    )

    assert engine.entry_rejection is (
        EntryRejection.REWARD_RISK_TOO_LOW
    )


def test_exact_minimum_rrr_accepted(config):

    request = make_request(
        anchored_target=AnchoredTarget(
            BASE + 152,

            minimum_reward_risk_bps=15_000
        )
    )

    engine = make_engine(config, request)

    engine.on_bar(
        bar(0, BASE + 2)
    )

    assert engine.is_open

    assert engine.position.reward_risk == Fraction(
        3, 2
    )


def test_entry_slippage_can_invalidate_geometry(config):

    config = replace(
        config,

        costs=ExecutionCosts(
            commission_per_side_cents=75,

            entry_slippage_ticks=1
        )
    )

    request = make_request(
        anchored_target=AnchoredTarget(
            BASE + 152,

            minimum_reward_risk_bps=15_000
        )
    )

    engine = make_engine(config, request)

    # Raw opening offers exactly 1.5R.
    # Adverse entry slippage reduces it.

    engine.on_bar(
        bar(0, BASE + 2)
    )

    assert engine.status is (
        IncrementalStatus.ENTRY_REJECTED
    )

    assert engine.entry_rejection is (
        EntryRejection.REWARD_RISK_TOO_LOW
    )

    assert engine.lifecycle.account.commissions_cents == 0


def test_rejection_matches_retrospective_replay(config):

    request = make_request()

    candles = (
        bar(0, BASE + 152),

        bar(1, BASE - 50)
    )

    engine = make_engine(config, request)

    engine.on_bar(candles[0])

    reference = replay_trade(
        request,

        config,

        candles,

        exit_deadline=START + timedelta(seconds=5)
    )

    assert reference.status is ReplayStatus.ENTRY_REJECTED

    assert reference.entry_rejection == engine.entry_rejection

    assert reference.entry_decision_at == engine.finished_at

    assert reference.position is None

    assert reference.trade is None


def test_rejection_ignores_later_candle_extrema(config):

    request = make_request()

    engine_a = make_engine(config, request)

    engine_b = make_engine(config, request)

    engine_a.on_bar(
        bar(0, BASE + 152)
    )

    engine_b.on_bar(
        bar(
            0,

            BASE + 152,

            high=BASE + 500,

            low=BASE - 500
        )
    )

    assert engine_a.status == engine_b.status

    assert (
        engine_a.entry_rejection
        == engine_b.entry_rejection
    )

    assert engine_a.position is None
    assert engine_b.position is None


def test_rejection_does_not_retry_later_price(config):

    request = make_request()

    result = replay_trade(
        request,

        config,

        (
            bar(0, BASE + 152),

            bar(1, BASE - 100),

            bar(2, BASE + 153)
        ),

        exit_deadline=START + timedelta(seconds=5)
    )

    assert result.status is ReplayStatus.ENTRY_REJECTED

    assert result.trade is None


# ==================================================
# Account authorization
# ==================================================

def test_pre_entry_authorization_can_cancel(config):

    engine = make_engine(
        config,

        make_request(),

        entry_validator=lambda: False
    )

    engine.on_bar(bar(0))

    assert engine.status is IncrementalStatus.CANCELLED

    assert engine.position is None

    assert engine.trade is None

    assert engine.lifecycle.account.trade_count == 0


# ==================================================
# FPT adapter
# ==================================================

@pytest.fixture
def setup():

    bars = (
        minute_bar(5, BASE - 500, BASE - 480),

        minute_bar(6, BASE - 480, BASE - 460),

        minute_bar(7, BASE - 460, BASE - 400)
    )

    snapshot = MarketSnapshot(
        as_of=bars[-1].end_timestamp,

        window=WINDOW,

        market_symbol=SYMBOL,

        fair_price_ticks=BASE,

        completed_bars=bars
    )

    result = detect_setup(
        snapshot,
        FPT_UPDATED
    )

    assert result is not None

    return result


def test_fixed_plan_adapter(setup):

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        BRACKET_FIXED
    ).plan

    intent = intent_from_plan(plan)

    assert intent.anchored_target is None

    assert intent.target_distance_ticks == 152


def test_adaptive_plan_adapter(setup):

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    intent = intent_from_plan(plan)

    assert intent.anchored_target is not None

    assert intent.anchored_target.price_ticks == (
        BASE - 100
    )

    assert intent.target_distance_ticks == 300


@pytest.mark.parametrize("offset", (-40, 0, 40, 300))
def test_execution_geometry_matches_planner(
    setup, offset
):

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    intent = intent_from_plan(plan)

    entry = setup.signal_price_ticks + offset

    resolution = resolve_bracket(plan, entry)

    rejection = intent.anchored_target.rejection(
        intent.direction,

        entry,

        intent.stop_distance_ticks
    )

    assert resolution.accepted == (rejection is None)

    if resolution.accepted:

        assert (
            intent.anchored_target.distance_ticks(
                intent.direction,
                entry
            )

            == resolution.geometry.target_distance_ticks
        )

    else:

        assert resolution.rejection.value == rejection.value


# ==================================================
# End-to-end causal scheduler integration
# ==================================================

def make_history(entry_price):

    candles = (
        # Opening doji: no continuation entry.

        bar(0, BASE),

        bar(59, BASE),

        # Three observed reversion candles.

        bar(300, BASE - 500),

        bar(359, BASE - 480),

        bar(360, BASE - 480),

        bar(419, BASE - 460),

        bar(420, BASE - 460),

        bar(479, BASE - 400),

        # First eligible execution observation.

        bar(480, entry_price),

        bar(
            481,

            entry_price,

            high=max(
                entry_price,
                BASE - 99
            )
        )
    )

    return extract_window_history(
        WINDOW,

        SYMBOL,

        candles
    )


def run_window(config, entry_price):

    strategy = FPTStrategy(
        FPT_UPDATED,

        BRACKET_ADAPTIVE,

        record_decisions=True
    )

    risk = FixedRiskPolicy(5000)

    runner = CausalLifecycleRunner(
        execution_config=config,

        risk_policies=StageRiskPolicies(
            evaluation=risk,

            funded=risk,

            live=risk
        ),

        strategy_factory=lambda: strategy,

        flatten_lead_seconds=60
    )

    lifecycle = account()

    results = runner._run_window(
        lifecycle,

        make_history(entry_price)
    )

    first_signal = next(
        result

        for result in results

        if result.opportunity.submitted_at
        == START + timedelta(seconds=480)
    )

    return first_signal, strategy, lifecycle


def test_fpt_scheduler_executes_anchored_target(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 360
    )

    assert result.status is OpportunityStatus.EXECUTED

    assert result.planned_reward_risk == 3

    assert result.executed_reward_risk == Fraction(
        13, 5
    )

    trade = result.execution.settled_trade

    assert trade.exit_reason is FillReason.TAKE_PROFIT

    assert trade.position.target_price_ticks == BASE - 100

    assert trade.exit.price_ticks == BASE - 100

    assert trade.net_pnl_cents == 13_000


def test_fpt_scheduler_preserves_rejection(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 100
    )

    assert result.status is OpportunityStatus.ENTRY_REJECTED

    assert result.entry_rejection is (
        EntryRejection.TARGET_REACHED
    )

    assert result.execution is None

    assert result.executed_reward_risk is None

    assert result.net_pnl_cents is None

    feedback = next(
        event

        for event in strategy.feedback

        if event.submitted_at
        == START + timedelta(seconds=480)
    )

    assert feedback.status is (
        IncrementalStatus.ENTRY_REJECTED
    )

    assert not feedback.losing

    assert not feedback.winning

    assert feedback.trade is None

# ==================================================
# Milestone 6.6 — Decision inspection
# ==================================================

from openquant.strategy.fpt import (
    FPTDecision,
    InspectionRecord,
    build_inspection_records
)


def matching_decision(strategy, result):

    return next(
        decision

        for decision in strategy.decisions

        if decision.setup.timestamp
        == result.opportunity.submitted_at
    )


def test_inspection_preserves_executed_trade(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 360
    )

    decision = matching_decision(
        strategy,
        result
    )

    records = build_inspection_records(
        (decision,),
        (result,)
    )

    assert len(records) == 1

    record = records[0]

    assert record.status == "executed"

    assert record.trade is (
        result.execution.settled_trade
    )

    assert record.plan.reward_risk == 3

    assert record.trade.position.reward_risk == (
        Fraction(13, 5)
    )

    assert record.decision.account is not None


def test_inspection_preserves_entry_rejection(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 100
    )

    decision = matching_decision(
        strategy,
        result
    )

    record = build_inspection_records(
        (decision,),
        (result,)
    )[0]

    assert record.status == "entry_rejected"

    assert record.rejection == "target_reached"

    assert record.plan is not None

    assert record.trade is None


def test_inspection_preserves_plan_rejection(setup):

    policy = replace(
        BRACKET_ADAPTIVE,

        minimum_reward_risk_bps=40_000
    )

    rejected = plan_bracket(
        setup,

        FPT_UPDATED,

        policy
    )

    assert not rejected.accepted

    decision = FPTDecision(
        setup=setup,

        result=rejected
    )

    record = build_inspection_records(
        (decision,),
        ()
    )[0]

    assert record.status == "plan_rejected"

    assert record.rejection == "reward_risk_too_low"

    assert record.plan is None

    assert record.trade is None


def test_inspection_rejects_missing_result(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 360
    )

    decision = matching_decision(
        strategy,
        result
    )

    with pytest.raises(
        ValueError,

        match="Missing execution result"
    ):

        build_inspection_records(
            (decision,),
            ()
        )


def test_inspection_rejects_duplicate_results(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 360
    )

    decision = matching_decision(
        strategy,
        result
    )

    with pytest.raises(
        ValueError,

        match="Duplicate opportunity"
    ):

        build_inspection_records(
            (decision,),

            (result, result)
        )


def test_inspection_rejects_duplicate_decisions(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 360
    )

    decision = matching_decision(
        strategy,
        result
    )

    with pytest.raises(
        ValueError,

        match="Duplicate FPT decision"
    ):

        build_inspection_records(
            (decision, decision),

            (result,)
        )


def test_inspection_rejects_modified_plan(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 360
    )

    decision = matching_decision(
        strategy,
        result
    )

    modified = replace(
        result,

        opportunity=replace(
            result.opportunity,

            target_distance_ticks=999
        )
    )

    with pytest.raises(
        ValueError,

        match="Execution differs"
    ):

        build_inspection_records(
            (decision,),

            (modified,)
        )


def test_inspection_rejects_unmatched_results(config):

    result, strategy, lifecycle = run_window(
        config,
        BASE - 360
    )

    with pytest.raises(
        ValueError,

        match="Unmatched opportunity"
    ):

        build_inspection_records(
            (),

            (result,)
        )


def test_decision_recording_disabled_by_default():

    strategy = FPTStrategy()

    strategy.on_window_start(WINDOW)

    snapshot = MarketSnapshot(
        as_of=START + timedelta(minutes=1),

        window=WINDOW,

        market_symbol=SYMBOL,

        fair_price_ticks=BASE,

        completed_bars=(
            minute_bar(
                0,
                BASE,
                BASE + 80
            ),
        )
    )

    intent = strategy.on_bar(snapshot)

    assert intent is not None

    assert strategy.decisions == []

    assert strategy.setup_counts["opening"] == 1


# ==================================================
# Visualization smoke tests
# ==================================================

def test_inspector_renders_actual_trade(
    config, tmp_path
):

    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    from openquant.strategy.fpt.visualization import (
        FPTInspector,
        describe_record
    )

    result, strategy, lifecycle = run_window(
        config,
        BASE - 360
    )

    decision = matching_decision(
        strategy,
        result
    )

    records = build_inspection_records(
        (decision,),
        (result,)
    )

    inspector = FPTInspector(
        make_history(BASE - 360),

        records,

        FPT_UPDATED
    )

    try:

        assert inspector.selected is records[0]

        description = describe_record(
            inspector.selected
        )

        assert "EXECUTED" in description

        assert "3.000" in description

        assert "2.600" in description

        assert "take_profit" in description

        output = tmp_path / "fpt.png"

        inspector.figure.savefig(output)

        assert output.exists()

        assert output.stat().st_size > 0

    finally:

        plt.close(inspector.figure)


def test_inspector_handles_empty_records():

    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    from openquant.strategy.fpt.visualization import (
        FPTInspector
    )

    inspector = FPTInspector(
        make_history(BASE - 360),

        (),

        FPT_UPDATED
    )

    try:

        assert inspector.selected is None

        assert inspector.visible_records == ()

    finally:

        plt.close(inspector.figure)