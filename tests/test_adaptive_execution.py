import pytest

from openquant.research.fpt_outcomes import SetupOutcome
from openquant.execution import ReplayResult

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

# ==================================================
# Milestone 6.7A — Historical outcome research
# ==================================================

from openquant.research.fpt_outcomes import (
    OutcomePolicy,
    evaluate_setup,
    iter_window_outcomes,
    summarize_outcomes
)


# ==================================================
# Scheduled flattening
# ==================================================

def test_replay_flattens_at_observed_open(config):

    request = make_request(anchored_target=None)

    candles = (
        bar(0, BASE),

        # No observation at the scheduled cutoff.
        bar(
            3,
            BASE + 10,
            high=BASE + 200,
            low=BASE - 200
        )
    )

    result = replay_trade(
        request,
        config,
        candles,
        exit_deadline=START + timedelta(seconds=5),
        flatten_at=START + timedelta(seconds=2)
    )

    assert result.status is ReplayStatus.CLOSED

    assert result.trade.exit_reason is FillReason.SESSION_END

    assert result.trade.exit.price_ticks == BASE + 10

    assert result.trade.net_pnl_cents == 500

    assert result.missing_seconds_while_open == 2


def test_flatten_matches_incremental_execution(config):

    request = make_request(anchored_target=None)

    candles = (
        bar(0, BASE),
        bar(
            3,
            BASE + 10,
            high=BASE + 200,
            low=BASE - 200
        )
    )

    flatten_at = START + timedelta(seconds=2)

    engine = make_engine(
        config,
        request,
        flatten_at=flatten_at
    )

    for candle in candles:
        engine.on_bar(candle)

    reference = replay_trade(
        request,
        config,
        candles,
        exit_deadline=START + timedelta(seconds=5),
        flatten_at=flatten_at
    )

    assert engine.status is IncrementalStatus.SETTLED

    assert reference.trade == engine.trade


@pytest.mark.parametrize(
    "opening,reason,price",
    (
        (
            BASE + 153,
            FillReason.TAKE_PROFIT,
            BASE + 152
        ),
        (
            BASE - 101,
            FillReason.STOP_LOSS,
            BASE - 101
        )
    )
)
def test_resting_bracket_has_flatten_priority(
    config, opening, reason, price
):

    result = replay_trade(
        make_request(anchored_target=None),
        config,
        (
            bar(0, BASE),
            bar(2, opening)
        ),
        exit_deadline=START + timedelta(seconds=5),
        flatten_at=START + timedelta(seconds=2)
    )

    assert result.trade.exit_reason is reason

    assert result.trade.exit.price_ticks == price


def test_pending_order_expires_at_cutoff(config):

    result = replay_trade(
        make_request(),
        config,
        (bar(2, BASE),),
        exit_deadline=START + timedelta(seconds=5),
        flatten_at=START + timedelta(seconds=2)
    )

    assert result.status is ReplayStatus.NO_ENTRY

    assert result.position is None
    assert result.trade is None


def test_missing_flatten_price_remains_unresolved(config):

    result = replay_trade(
        make_request(anchored_target=None),
        config,
        (bar(0, BASE),),
        exit_deadline=START + timedelta(seconds=5),
        flatten_at=START + timedelta(seconds=2)
    )

    assert result.status is ReplayStatus.OPEN_AT_DEADLINE

    assert result.position is not None

    assert result.trade is None
    assert result.net_pnl_cents is None


# ==================================================
# Outcome research
# ==================================================

def test_fixed_outcome(setup, config):

    outcome = evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy("fixed"),
        make_history(BASE - 360),
        config
    )

    assert outcome.status == "closed"

    assert outcome.trade.position.quantity == 1

    assert outcome.trade.exit_reason is FillReason.TAKE_PROFIT

    assert outcome.net_pnl_cents == 7600


def test_adaptive_outcome(setup, config):

    outcome = evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy(
            "adaptive",
            BRACKET_ADAPTIVE
        ),
        make_history(BASE - 360),
        config
    )

    assert outcome.status == "closed"

    assert outcome.trade.position.target_price_ticks == BASE - 100

    assert outcome.trade.position.quantity == 1

    assert outcome.net_pnl_cents == 13000

    assert outcome.net_return_r == Fraction(13, 5)


def test_outcome_preserves_entry_rejection(setup, config):

    outcome = evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy(
            "adaptive",
            BRACKET_ADAPTIVE
        ),
        make_history(BASE - 100),
        config
    )

    assert outcome.status == "entry_rejected"

    assert outcome.trade is None

    assert outcome.net_pnl_cents is None

    assert outcome.replay.entry_rejection is (
        EntryRejection.TARGET_REACHED
    )


def test_outcome_preserves_plan_rejection(setup, config):

    policy = replace(
        BRACKET_ADAPTIVE,
        minimum_reward_risk_bps=40_000
    )

    outcome = evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy("filtered", policy),
        make_history(BASE - 360),
        config
    )

    assert outcome.status == "plan_rejected"

    assert outcome.replay is None
    assert outcome.trade is None


def test_reversion_stop_override(setup, config):

    outcome = evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy(
            "tight",
            BRACKET_ADAPTIVE,
            reversion_stop_ticks=40
        ),
        make_history(BASE - 360),
        config
    )

    assert outcome.planning.plan.stop_distance_ticks == 40

    assert outcome.planning.plan.target_distance_ticks == 300

    assert FPT_UPDATED.stop_distance_ticks == 100


def test_reversion_override_preserves_opening(config):

    candle = minute_bar(
        0,
        BASE,
        BASE + 80
    )

    snapshot = MarketSnapshot(
        as_of=candle.end_timestamp,
        window=WINDOW,
        market_symbol=SYMBOL,
        fair_price_ticks=BASE,
        completed_bars=(candle,)
    )

    opening = detect_setup(snapshot, FPT_UPDATED)

    history = extract_window_history(
        WINDOW,
        SYMBOL,
        (
            bar(0, BASE),
            bar(59, BASE + 80),
            bar(60, BASE + 80),
            bar(61, BASE + 233)
        )
    )

    outcome = evaluate_setup(
        opening,
        FPT_UPDATED,
        OutcomePolicy(
            "tight",
            BRACKET_ADAPTIVE,
            reversion_stop_ticks=40
        ),
        history,
        config
    )

    assert outcome.planning.plan.stop_distance_ticks == 100

    assert outcome.planning.plan.target_distance_ticks == 152


def test_outcome_rejects_signal_at_cutoff(setup, config):

    lead = int(
        (WINDOW.end - setup.timestamp).total_seconds()
    )

    outcome = evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy("fixed"),
        make_history(BASE - 360),
        config,
        flatten_lead_seconds=lead
    )

    assert outcome.status == "after_cutoff"

    assert outcome.replay is None

    assert outcome.trade is None


def test_window_outcomes_preserve_policy_order(config):

    policies = (
        OutcomePolicy("fixed"),
        OutcomePolicy("adaptive", BRACKET_ADAPTIVE)
    )

    outcomes = tuple(
        iter_window_outcomes(
            make_history(BASE - 360),
            FPT_UPDATED,
            policies,
            config
        )
    )

    assert outcomes

    assert len(outcomes) % 2 == 0

    for index in range(0, len(outcomes), 2):

        first = outcomes[index]
        second = outcomes[index + 1]

        assert first.setup is second.setup

        assert first.policy.name == "fixed"

        assert second.policy.name == "adaptive"


# ==================================================
# Statistical accounting
# ==================================================

def test_empty_outcome_statistics():

    stats = summarize_outcomes(())

    assert stats.attempts == 0
    assert stats.closed == 0

    assert stats.win_rate is None

    assert stats.expectancy_cents is None

    assert stats.profit_factor is None


def test_summary_of_winning_outcome(setup, config):

    outcome = evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy("adaptive", BRACKET_ADAPTIVE),
        make_history(BASE - 360),
        config
    )

    stats = summarize_outcomes((outcome,))

    assert stats.attempts == 1
    assert stats.closed == 1
    assert stats.wins == 1
    assert stats.losses == 0

    assert stats.win_rate == 1

    assert stats.expectancy_cents == 13000

    assert stats.mean_net_r == Fraction(13, 5)

    assert stats.profit_factor == float("inf")

    assert dict(stats.exit_reasons) == {
        "take_profit": 1
    }


def test_rejections_are_not_counted_as_losses(setup, config):

    outcome = evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy("adaptive", BRACKET_ADAPTIVE),
        make_history(BASE - 100),
        config
    )

    stats = summarize_outcomes((outcome,))

    assert stats.attempts == 1

    assert stats.closed == 0

    assert stats.wins == 0
    assert stats.losses == 0
    assert stats.breakeven == 0

    assert stats.expectancy_cents is None

    assert dict(stats.statuses) == {
        "entry_rejected": 1
    }


def test_unresolved_outcomes_are_reported(setup):

    outcome = SetupOutcome(
        policy=OutcomePolicy("fixed"),

        setup=setup,

        planning=plan_bracket(
            setup,
            FPT_UPDATED,
            BRACKET_FIXED
        ),

        replay=ReplayResult(
            status=ReplayStatus.OPEN_AT_DEADLINE
        )
    )

    stats = summarize_outcomes((outcome,))

    assert stats.attempts == 1

    assert stats.closed == 0

    assert stats.unresolved == 1

    assert stats.expectancy_cents is None    

# ==================================================
# Milestone 6.7B — Prepared replay and outcome archives
# ==================================================

import sqlite3

from contextlib import closing

from openquant.execution import PreparedReplay

from openquant.research.outcome_archive import (
    outcome_row,
    write_outcome_archive,
    verify_outcome_archive
)


# ==================================================
# Prepared replay
# ==================================================

def test_prepared_replay_matches_reference(config):

    request = make_request()

    candles = (
        bar(0, BASE),
        bar(1, BASE + 30),
        bar(2, BASE + 153)
    )

    prepared = PreparedReplay(
        candles,
        SYMBOL
    )

    settings = {
        "exit_deadline": START + timedelta(seconds=5)
    }

    reference = replay_trade(
        request,
        config,
        candles,
        **settings
    )

    actual = replay_trade(
        request,
        config,
        prepared,
        **settings
    )

    assert actual == reference


def test_prepared_source_ignores_pre_signal_bars(config):

    request = replace(
        make_request(),
        submitted_at=START + timedelta(seconds=2)
    )

    candles = (
        bar(0, BASE + 500),

        bar(1, BASE - 500),

        bar(2, BASE),

        bar(3, BASE + 153)
    )

    reference = replay_trade(
        request,
        config,
        candles[2:],
        exit_deadline=START + timedelta(seconds=5)
    )

    actual = replay_trade(
        request,
        config,
        PreparedReplay(candles, SYMBOL),
        exit_deadline=START + timedelta(seconds=5)
    )

    assert actual == reference


def test_prepared_source_rejects_unordered_candles():

    with pytest.raises(ValueError):

        PreparedReplay(
            (bar(1), bar(0)),
            SYMBOL
        )


def test_prepared_source_rejects_duplicate_candles():

    with pytest.raises(ValueError):

        PreparedReplay(
            (bar(0), bar(0)),
            SYMBOL
        )


def test_prepared_source_rejects_wrong_symbol():

    with pytest.raises(ValueError):

        PreparedReplay(
            (bar(0),),
            "NQU5"
        )


def test_prepared_source_contract_mismatch(config):

    prepared = PreparedReplay(
        (
            replace(
                bar(0),
                symbol="NQU5"
            ),
        ),
        "NQU5"
    )

    with pytest.raises(ValueError):

        replay_trade(
            make_request(),
            config,
            prepared,
            exit_deadline=START + timedelta(seconds=5)
        )


def test_prepared_source_copies_mutable_input():

    candles = [bar(0)]

    prepared = PreparedReplay(
        candles,
        SYMBOL
    )

    candles.append(bar(1))

    assert len(prepared.bars) == 1


def test_prepared_replay_with_flattening(config):

    candles = (
        bar(0, BASE),

        bar(
            3,
            BASE + 10,
            high=BASE + 200,
            low=BASE - 200
        )
    )

    request = make_request(
        anchored_target=None
    )

    options = {
        "exit_deadline": START + timedelta(seconds=5),
        "flatten_at": START + timedelta(seconds=2)
    }

    reference = replay_trade(
        request,
        config,
        candles,
        **options
    )

    actual = replay_trade(
        request,
        config,
        PreparedReplay(candles, SYMBOL),
        **options
    )

    assert actual == reference

    assert actual.trade.exit_reason is FillReason.SESSION_END


@pytest.mark.parametrize(
    "entry",
    (
        BASE - 360,
        BASE - 100
    )
)
def test_prepared_window_outcomes_match_reference(
    config, entry
):

    history = make_history(entry)

    policies = (
        OutcomePolicy("fixed"),

        OutcomePolicy(
            "adaptive",
            BRACKET_ADAPTIVE
        ),

        OutcomePolicy(
            "tight",
            BRACKET_ADAPTIVE,
            reversion_stop_ticks=40
        )
    )

    reference = tuple(
        iter_window_outcomes(
            history,
            FPT_UPDATED,
            policies,
            config,
            use_prepared=False
        )
    )

    actual = tuple(
        iter_window_outcomes(
            history,
            FPT_UPDATED,
            policies,
            config,
            use_prepared=True
        )
    )

    assert actual

    assert actual == reference


def test_prepared_history_mismatch(setup, config):

    history = make_history(BASE - 360)

    other = make_history(BASE - 100)

    prepared = PreparedReplay(
        other.bars,
        SYMBOL
    )

    with pytest.raises(
        ValueError,
        match="Prepared source does not match history"
    ):

        evaluate_setup(
            setup,
            FPT_UPDATED,
            OutcomePolicy("fixed"),
            history,
            config,
            prepared=prepared
        )


# ==================================================
# Outcome archive helpers
# ==================================================

@pytest.fixture
def winning_outcome(setup, config):

    return evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy(
            "adaptive",
            BRACKET_ADAPTIVE
        ),
        make_history(BASE - 360),
        config
    )


@pytest.fixture
def rejected_outcome(setup, config):

    return evaluate_setup(
        setup,
        FPT_UPDATED,
        OutcomePolicy(
            "adaptive",
            BRACKET_ADAPTIVE
        ),
        make_history(BASE - 100),
        config
    )


def read_rows(path):

    with closing(
        sqlite3.connect(path)
    ) as connection:

        connection.row_factory = sqlite3.Row

        return [
            dict(row)

            for row in connection.execute(
                "SELECT * FROM outcomes"
            )
        ]


# ==================================================
# Row conversion
# ==================================================

def test_archive_row_preserves_exact_outcome(
    winning_outcome
):

    row = outcome_row(winning_outcome)

    assert row["status"] == "closed"

    assert row["planned_stop_ticks"] == 100

    assert row["planned_target_ticks"] == 300

    assert row["actual_target_distance_ticks"] == 260

    assert row["actual_target_price_ticks"] == BASE - 100

    assert row["initial_risk_cents"] == 5000

    assert row["net_pnl_cents"] == 13000

    assert row["commission_cents"] == 0

    assert row["quantity"] == 1

    assert row["exit_reason"] == "take_profit"


def test_archive_preserves_unexecuted_order(
    rejected_outcome
):

    row = outcome_row(rejected_outcome)

    assert row["status"] == "entry_rejected"

    assert row["rejection"] == "target_reached"

    assert row["planned_target_ticks"] == 300

    assert row["entry_price_ticks"] is None

    assert row["net_pnl_cents"] is None

    assert row["commission_cents"] is None


# ==================================================
# Persistence
# ==================================================

def test_archive_round_trip(
    tmp_path, winning_outcome
):

    path = tmp_path / "research.sqlite"

    metadata = {
        "partition": "development",
        "preset": "updated",
        "quantity": 1
    }

    manifest = write_outcome_archive(
        path,
        (winning_outcome,),
        metadata,
        expected_rows=1
    )

    assert path.exists()

    assert manifest["row_count"] == 1

    assert manifest["configuration"] == metadata

    assert verify_outcome_archive(path) == manifest

    rows = read_rows(path)

    assert rows == [
        outcome_row(winning_outcome)
    ]


def test_archive_rejected_outcome(
    tmp_path, rejected_outcome
):

    path = tmp_path / "rejected.sqlite"

    write_outcome_archive(
        path,
        (rejected_outcome,),
        {},
        expected_rows=1
    )

    rows = read_rows(path)

    assert rows[0]["status"] == "entry_rejected"

    assert rows[0]["net_pnl_cents"] is None


def test_archive_rejects_duplicate_identity(
    tmp_path, winning_outcome
):

    path = tmp_path / "duplicate.sqlite"

    with pytest.raises(sqlite3.IntegrityError):

        write_outcome_archive(
            path,
            (
                winning_outcome,
                winning_outcome
            ),
            {}
        )

    assert not path.exists()


def test_archive_preserves_multiple_policies(
    tmp_path, winning_outcome
):

    path = tmp_path / "policies.sqlite"

    second = replace(
        winning_outcome,
        policy=replace(
            winning_outcome.policy,
            name="second"
        )
    )

    write_outcome_archive(
        path,
        (winning_outcome, second),
        {},
        expected_rows=2
    )

    assert verify_outcome_archive(
        path
    )["row_count"] == 2


def test_archive_rejects_wrong_row_count(
    tmp_path, winning_outcome
):

    path = tmp_path / "invalid.sqlite"

    with pytest.raises(
        ValueError,
        match="row count mismatch"
    ):

        write_outcome_archive(
            path,
            (winning_outcome,),
            {},
            expected_rows=2
        )

    assert not path.exists()


def test_archive_cannot_be_overwritten(
    tmp_path, winning_outcome
):

    path = tmp_path / "research.sqlite"

    write_outcome_archive(
        path,
        (winning_outcome,),
        {"experiment": "first"}
    )

    with pytest.raises(FileExistsError):

        write_outcome_archive(
            path,
            (winning_outcome,),
            {"experiment": "second"}
        )

    manifest = verify_outcome_archive(path)

    assert manifest["configuration"] == {
        "experiment": "first"
    }


def test_archive_detects_manifest_corruption(
    tmp_path, winning_outcome
):

    path = tmp_path / "research.sqlite"

    write_outcome_archive(
        path,
        (winning_outcome,),
        {}
    )

    with closing(
        sqlite3.connect(path)
    ) as connection:

        with connection:

            connection.execute(
                "UPDATE manifest SET fingerprint = 'invalid'"
            )

    with pytest.raises(
        ValueError,
        match="Manifest fingerprint mismatch"
    ):

        verify_outcome_archive(path)


def test_archive_detects_deleted_rows(
    tmp_path, winning_outcome
):

    path = tmp_path / "research.sqlite"

    write_outcome_archive(
        path,
        (winning_outcome,),
        {}
    )

    with closing(
        sqlite3.connect(path)
    ) as connection:

        with connection:

            connection.execute(
                "DELETE FROM outcomes"
            )

    with pytest.raises(
        ValueError,
        match="Archive row count mismatch"
    ):

        verify_outcome_archive(path)

# ==================================================
# Milestone 6.7C — Conditional setup selection
# ==================================================

from openquant.strategy.fpt import (
    SetupFilter,
    MarketRegime
)


def opening_snapshot():

    candle = minute_bar(
        0,
        BASE,
        BASE + 80
    )

    return MarketSnapshot(
        as_of=candle.end_timestamp,

        window=WINDOW,

        market_symbol=SYMBOL,

        fair_price_ticks=BASE,

        completed_bars=(candle,)
    )


# ==================================================
# Filter validation
# ==================================================

@pytest.mark.parametrize(
    "parameters",
    (
        {"minimum_fair_ticks": -1},

        {"minimum_fair_ticks": 1.5},

        {"minimum_fair_ticks": True},

        {"maximum_fair_ticks": 0},

        {
            "minimum_fair_ticks": 100,
            "maximum_fair_ticks": 100
        },

        {
            "minimum_fair_ticks": 200,
            "maximum_fair_ticks": 100
        },

        {"regime": "invalid"}
    )
)
def test_setup_filter_invalid_configuration(parameters):

    with pytest.raises(ValueError):

        SetupFilter(**parameters)


def test_default_setup_filter(setup):

    assert SetupFilter().accepts(setup)


def test_reversion_filter_accepts_reversion(setup):

    selection = SetupFilter(
        regime=MarketRegime.REVERSION
    )

    assert selection.accepts(setup)


def test_continuation_filter_rejects_reversion(setup):

    selection = SetupFilter(
        regime=MarketRegime.CONTINUATION
    )

    assert selection.rejection(setup) == (
        "regime_filtered"
    )


def test_fair_distance_lower_bound_inclusive(setup):

    selection = SetupFilter(
        minimum_fair_ticks=400
    )

    assert setup.toward_fair_ticks == 400

    assert selection.accepts(setup)


def test_fair_distance_upper_bound_exclusive(setup):

    selection = SetupFilter(
        maximum_fair_ticks=400
    )

    assert selection.rejection(setup) == (
        "fair_distance_at_or_above_maximum"
    )


def test_fair_distance_below_minimum(setup):

    selection = SetupFilter(
        minimum_fair_ticks=401
    )

    assert selection.rejection(setup) == (
        "fair_distance_below_minimum"
    )


def test_fair_distance_inside_bounds(setup):

    selection = SetupFilter(
        minimum_fair_ticks=399,

        maximum_fair_ticks=401
    )

    assert selection.accepts(setup)


def test_distance_filter_preserves_continuation():

    setup = detect_setup(
        opening_snapshot(),
        FPT_UPDATED
    )

    assert setup is not None

    assert setup.regime is MarketRegime.CONTINUATION

    selection = SetupFilter(
        minimum_fair_ticks=1000
    )

    assert selection.accepts(setup)


# ==================================================
# Strategy integration
# ==================================================

def test_filtered_setup_does_not_submit_order(
    setup, monkeypatch
):

    monkeypatch.setattr(
        "openquant.strategy.fpt.strategy.detect_setup",

        lambda snapshot, config: setup
    )

    strategy = FPTStrategy(
        setup_filter=SetupFilter(
            regime=MarketRegime.CONTINUATION
        )
    )

    assert strategy.on_bar(None) is None

    assert sum(strategy.setup_counts.values()) == 0

    assert dict(strategy.selection_rejections) == {
        "regime_filtered": 1
    }

    assert not strategy.plan_rejections


def test_selected_setup_preserves_original_bracket(
    setup, monkeypatch
):

    monkeypatch.setattr(
        "openquant.strategy.fpt.strategy.detect_setup",

        lambda snapshot, config: setup
    )

    strategy = FPTStrategy(
        setup_filter=SetupFilter(
            regime=MarketRegime.REVERSION
        )
    )

    intent = strategy.on_bar(None)

    assert intent is not None

    assert intent.stop_distance_ticks == 100

    assert intent.target_distance_ticks == 152

    assert sum(strategy.setup_counts.values()) == 1

    assert not strategy.selection_rejections


def test_reversion_stop_override_in_strategy(
    setup, monkeypatch
):

    monkeypatch.setattr(
        "openquant.strategy.fpt.strategy.detect_setup",

        lambda snapshot, config: setup
    )

    strategy = FPTStrategy(
        bracket_policy=BRACKET_ADAPTIVE,

        reversion_stop_ticks=40
    )

    intent = strategy.on_bar(None)

    assert intent is not None

    assert intent.stop_distance_ticks == 40

    assert intent.target_distance_ticks == 300

    assert strategy.config.stop_distance_ticks == 100


def test_reversion_override_preserves_opening_bracket():

    baseline = FPTStrategy()

    modified = FPTStrategy(
        reversion_stop_ticks=40
    )

    snapshot = opening_snapshot()

    expected = baseline.on_bar(snapshot)

    actual = modified.on_bar(snapshot)

    assert expected is not None

    assert actual == expected

    assert actual.stop_distance_ticks == 100


def test_continuation_only_accepts_opening():

    strategy = FPTStrategy(
        setup_filter=SetupFilter(
            regime=MarketRegime.CONTINUATION
        )
    )

    assert strategy.on_bar(
        opening_snapshot()
    ) is not None


def test_reversion_only_blocks_opening():

    strategy = FPTStrategy(
        setup_filter=SetupFilter(
            regime=MarketRegime.REVERSION
        )
    )

    assert strategy.on_bar(
        opening_snapshot()
    ) is None

    assert dict(strategy.selection_rejections) == {
        "regime_filtered": 1
    }


def test_strategy_default_filter_backward_compatibility():

    snapshot = opening_snapshot()

    original = FPTStrategy()

    explicit = FPTStrategy(
        setup_filter=SetupFilter(),

        reversion_stop_ticks=None
    )

    assert original.on_bar(snapshot) == (
        explicit.on_bar(snapshot)
    )


@pytest.mark.parametrize(
    "stop",
    (0, -1, 1.5, True)
)
def test_strategy_rejects_invalid_reversion_stop(stop):

    with pytest.raises(ValueError):

        FPTStrategy(
            reversion_stop_ticks=stop
        )

# ==================================================
# Milestone 6.8A — Configurable strategy research
# ==================================================

from argparse import ArgumentParser

from scripts.fpt_parameters import (
    add_stage_risk_arguments,
    build_stage_risk_policies,
    add_market_arguments,
    apply_market_overrides
)

from openquant.strategy.fpt import (
    FPT_LEGACY,
    EntryMode,
    StructureMode,
    StructureConfirmation,
    DisplacementConfirmation,
    detect_opening_candidate
)

from openquant.simulation.enums import AccountStage


# ==================================================
# Stage-specific risk
# ==================================================

def test_default_stage_risk_policies():

    policies = build_stage_risk_policies(104)

    for stage in (
        AccountStage.EVALUATION,
        AccountStage.FUNDED,
        AccountStage.LIVE
    ):

        assert (
            policies.for_stage(stage).amount_cents
            == 10400
        )


def test_independent_stage_risk():

    policies = build_stage_risk_policies(
        104,

        evaluation=208,

        funded=52
    )

    assert (
        policies.for_stage(
            AccountStage.EVALUATION
        ).amount_cents
        == 20800
    )

    assert (
        policies.for_stage(
            AccountStage.FUNDED
        ).amount_cents
        == 5200
    )

    assert (
        policies.for_stage(
            AccountStage.LIVE
        ).amount_cents
        == 10400
    )


@pytest.mark.parametrize(
    "amount",
    (0, -1, True, 52.5)
)
def test_invalid_stage_risk(amount):

    with pytest.raises(ValueError):

        build_stage_risk_policies(
            104,
            funded=amount
        )


def test_stage_risk_argument_parsing():

    parser = ArgumentParser()

    add_stage_risk_arguments(parser)

    args = parser.parse_args([
        "--evaluation-risk", "208",

        "--funded-risk", "52"
    ])

    assert args.evaluation_risk == 208
    assert args.funded_risk == 52
    assert args.live_risk is None


# ==================================================
# Opening candle requirements
# ==================================================

def make_opening_snapshot(body_ticks):

    candle = minute_bar(
        0,
        BASE,
        BASE + body_ticks
    )

    return MarketSnapshot(
        as_of=candle.end_timestamp,

        window=WINDOW,

        market_symbol=SYMBOL,

        fair_price_ticks=BASE,

        completed_bars=(candle,)
    )


@pytest.mark.parametrize(
    "body_ticks",
    (1, -1, 80, -80)
)
def test_default_opening_preserved(body_ticks):

    snapshot = make_opening_snapshot(
        body_ticks
    )

    assert detect_opening_candidate(
        snapshot,
        FPT_UPDATED
    ) is not None


@pytest.mark.parametrize(
    "body_ticks",
    (39, -39)
)
def test_small_opening_rejected(body_ticks):

    config = replace(
        FPT_UPDATED,

        opening=replace(
            FPT_UPDATED.opening,

            minimum_body_ticks=40
        )
    )

    snapshot = make_opening_snapshot(
        body_ticks
    )

    assert detect_opening_candidate(
        snapshot,
        config
    ) is None


@pytest.mark.parametrize(
    "body_ticks",
    (40, -40)
)
def test_exact_minimum_opening_accepted(
    body_ticks
):

    config = replace(
        FPT_UPDATED,

        opening=replace(
            FPT_UPDATED.opening,

            minimum_body_ticks=40
        )
    )

    snapshot = make_opening_snapshot(
        body_ticks
    )

    assert detect_opening_candidate(
        snapshot,
        config
    ) is not None


def test_opening_disabled():

    config = replace(
        FPT_UPDATED,

        opening=replace(
            FPT_UPDATED.opening,

            enabled=False
        )
    )

    assert detect_opening_candidate(
        make_opening_snapshot(80),

        config
    ) is None


def test_minimum_body_does_not_scale_bracket():

    config = replace(
        FPT_UPDATED,

        opening=replace(
            FPT_UPDATED.opening,

            minimum_body_ticks=40
        )
    )

    setup = detect_setup(
        make_opening_snapshot(80),

        config
    )

    assert setup is not None

    result = plan_bracket(
        setup,
        config,
        BRACKET_FIXED
    )

    assert result.plan.stop_distance_ticks == 100

    assert result.plan.target_distance_ticks == 152


def test_large_opening_scales_bracket():

    setup = detect_setup(
        make_opening_snapshot(101),

        FPT_UPDATED
    )

    result = plan_bracket(
        setup,

        FPT_UPDATED,

        BRACKET_FIXED
    )

    assert result.plan.stop_distance_ticks == 200

    assert result.plan.target_distance_ticks == 304


# ==================================================
# Shared strategy configuration
# ==================================================

def market_args(*arguments):

    parser = ArgumentParser()

    add_market_arguments(parser)

    return parser.parse_args(arguments)


@pytest.mark.parametrize(
    "preset",
    (FPT_LEGACY, FPT_UPDATED)
)
def test_empty_overrides_preserve_preset(preset):

    config = apply_market_overrides(
        preset,
        market_args()
    )

    assert config == preset


def test_market_parameter_overrides():

    args = market_args(
        "--continuation-minutes", "10",

        "--opening-min-body-ticks", "40",

        "--opening-multiplier", "1",

        "--displacement-body-ratio-bps",
        "15000",

        "--entry-mode", "both",

        "--structure-mode", "swing",

        "--structure-confirmation", "wick",

        "--displacement-confirmation", "body",

        "--technical-continuation", "on",

        "--target-ticks", "200"
    )

    config = apply_market_overrides(
        FPT_UPDATED,
        args
    )

    assert config.continuation_minutes == 10

    assert config.opening.minimum_body_ticks == 40

    assert config.opening.large_body_multiplier == 1

    assert (
        config.displacement.body_ratio_threshold_bps
        == 15000
    )

    assert config.entry.mode is EntryMode.BOTH

    assert config.structure.mode is StructureMode.SWING

    assert (
        config.structure.confirmation
        is StructureConfirmation.WICK
    )

    assert (
        config.displacement.confirmation
        is DisplacementConfirmation.BODY
    )

    assert config.entry.allow_continuation_technical

    assert config.target_distance_ticks == 200


def test_market_overrides_do_not_mutate_baseline():

    config = apply_market_overrides(
        FPT_UPDATED,

        market_args(
            "--continuation-minutes", "15",

            "--opening-min-body-ticks", "40"
        )
    )

    assert config.continuation_minutes == 15

    assert FPT_UPDATED.continuation_minutes == 5

    assert (
        FPT_UPDATED.opening.minimum_body_ticks
        == 1
    )


def test_invalid_opening_body_rejected():

    with pytest.raises(ValueError):

        apply_market_overrides(
            FPT_UPDATED,

            market_args(
                "--opening-min-body-ticks", "0"
            )
        )


def test_invalid_structure_lookback_rejected():

    with pytest.raises(ValueError):

        apply_market_overrides(
            FPT_UPDATED,

            market_args(
                "--structure-lookback", "0"
            )
        )