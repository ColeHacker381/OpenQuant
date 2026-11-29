import pytest

from dataclasses import replace
from datetime import datetime, timezone, timedelta
from fractions import Fraction
from itertools import islice

from openquant.propfirm.prop_firm import PropFirm

from openquant.propfirm.ruleset import (
    Ruleset,
    EvaluationRules,
    FundedRules,
    DrawdownRules,
    DrawdownType,
    BalanceReference,
    DailyLossRules,
    BreachAction,
    FeeRules,
    PayoutRules
)

from openquant.propfirm.revision import (
    FirmRevision,
    RevisionMetadata
)

from openquant.propfirm.validation import SimulationMode

from openquant.simulation.enums import (
    AccountStage,
    AccountStatus,
    TerminationReason
)

from openquant.simulation.lifecycle import (
    AccountLifecycle
)

from openquant.simulation.outcomes import (
    TradeOpportunity,
    ReplayOutcomeSource,
    BernoulliOutcomeSource,
    scale_return
)

from openquant.simulation.policies import (
    FixedRiskPolicy,
    DrawdownRelativeRiskPolicy,
    StageRiskPolicies,
    MaximumPayoutPolicy,
    BufferPayoutPolicy,
    NoPayoutPolicy,
    ResetPolicy,
    ActivationPolicy
)

from openquant.simulation.simulator import (
    AccountSimulator,
    SimulationConfig,
    SimulationStopReason,
    session_timestamps
)


# ==================================================
# Fixtures and helpers
# ==================================================

@pytest.fixture
def timestamp():

    return datetime(
        2026, 1, 5, 14, 30,
        tzinfo=timezone.utc
    )


@pytest.fixture
def revision():

    return FirmRevision(
        firm=PropFirm(
            "OpenQuant Test Firm",

            Ruleset(
                account_name="25K",

                account_size=25_000,

                evaluation=EvaluationRules(
                    profit_target=500,

                    drawdown=DrawdownRules(
                        DrawdownType.STATIC,
                        1000
                    ),

                    fees=FeeRules(
                        purchase=100,
                        reset=75
                    ),

                    minimum_trading_days=1
                ),

                funded=FundedRules(
                    drawdown=DrawdownRules(
                        DrawdownType.STATIC,
                        1000
                    ),

                    fees=FeeRules(
                        activation=50
                    ),

                    payout=PayoutRules(
                        profit_split=0.90,
                        minimum_amount=250,
                        maximum_amount=1000
                    )
                )
            )
        ),

        metadata=RevisionMetadata()
    )


def modify_stage(revision, stage, **kwargs):

    ruleset = revision.firm.ruleset

    updated = replace(
        getattr(ruleset, stage),
        **kwargs
    )

    return replace(
        revision,

        firm=replace(
            revision.firm,

            ruleset=replace(
                ruleset,
                **{stage: updated}
            )
        )
    )


def replay(*days):

    return ReplayOutcomeSource(
        tuple(
            tuple(
                TradeOpportunity(
                    Fraction(value)
                )

                for value in day
            )

            for day in days
        )
    )


@pytest.fixture
def make_simulator(revision, timestamp):

    def factory(
        source,
        *,
        custom_revision=None,
        evaluation_risk=10_000,
        funded_risk=10_000,
        maximum_sessions=10,
        commission=0,
        strict=True,
        mode=SimulationMode.FULL_LIFECYCLE,
        payout_policy=None,
        maximum_resets=0,
        activate=True
    ):

        return AccountSimulator(
            revision=(
                revision

                if custom_revision is None

                else custom_revision
            ),

            source=source,

            risk_policies=StageRiskPolicies(
                evaluation=FixedRiskPolicy(
                    evaluation_risk
                ),

                funded=FixedRiskPolicy(
                    funded_risk
                ),

                live=FixedRiskPolicy(
                    funded_risk
                )
            ),

            config=SimulationConfig(
                start=timestamp,

                maximum_sessions=maximum_sessions,

                commission_cents=commission,

                mode=mode,

                require_verified=False,

                strict=strict
            ),

            payout_policy=(
                MaximumPayoutPolicy()

                if payout_policy is None

                else payout_policy
            ),

            reset_policy=ResetPolicy(
                maximum_resets
            ),

            activation_policy=ActivationPolicy(
                activate
            )
        )

    return factory


# ==================================================
# Outcome model tests
# ==================================================

@pytest.mark.parametrize(
    "risk,multiple,expected",
    [
        (10_000, Fraction(1), 10_000),

        (10_000, Fraction(-1), -10_000),

        (10_000, Fraction(38, 25), 15_200),

        (10_000, Fraction(0), 0),

        (100, Fraction(1, 3), 33),

        (100, Fraction(-1, 3), -34)
    ]
)
def test_scale_return(risk, multiple, expected):

    assert scale_return(
        risk,
        multiple
    ) == expected


def test_invalid_trade_return():

    with pytest.raises(TypeError):

        TradeOpportunity(1.52)


def test_invalid_intratrade_path():

    with pytest.raises(TypeError):

        TradeOpportunity(
            Fraction(1),

            intratrade_path_r=(0.5,)
        )


def test_replay_source():

    source = replay(
        [1, -1],
        [2],
        []
    )

    sessions = list(source.sessions(42))

    assert len(sessions) == 3

    assert sessions[0][0].return_r == 1

    assert sessions[0][1].return_r == -1

    assert sessions[2] == ()


def test_bernoulli_determinism():

    source = BernoulliOutcomeSource(
        0.41,
        Fraction(38, 25),
        5
    )

    first = tuple(
        islice(source.sessions(42), 20)
    )

    second = tuple(
        islice(source.sessions(42), 20)
    )

    assert first == second


def test_bernoulli_all_wins():

    source = BernoulliOutcomeSource(
        1.0,
        Fraction(2),
        10
    )

    session = next(source.sessions(42))

    assert all(
        trade.return_r == 2
        for trade in session
    )


def test_bernoulli_all_losses():

    source = BernoulliOutcomeSource(
        0.0,
        Fraction(2),
        10
    )

    session = next(source.sessions(42))

    assert all(
        trade.return_r == -1
        for trade in session
    )


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("nan"), True]
)
def test_invalid_win_probability(probability):

    with pytest.raises(ValueError):

        BernoulliOutcomeSource(
            probability,
            Fraction(2),
            5
        )


# ==================================================
# Configuration and calendar
# ==================================================

@pytest.mark.parametrize(
    "count",
    [0, -1, True, 1.5]
)
def test_invalid_session_count(timestamp, count):

    with pytest.raises(ValueError):

        SimulationConfig(
            start=timestamp,
            maximum_sessions=count
        )


def test_invalid_commission(timestamp):

    with pytest.raises(ValueError):

        SimulationConfig(
            start=timestamp,
            commission_cents=-1
        )


def test_session_calendar_skips_weekends():

    friday = datetime(
        2026, 1, 9, 14, 30,
        tzinfo=timezone.utc
    )

    sessions = list(
        session_timestamps(friday, 3)
    )

    assert sessions == [
        friday,

        friday + timedelta(days=3),

        friday + timedelta(days=4)
    ]


# ==================================================
# Risk policies
# ==================================================

def test_fixed_risk():

    policy = FixedRiskPolicy(10_000)

    assert policy.risk_cents(None) == 10_000


def test_invalid_fixed_risk():

    with pytest.raises(ValueError):

        FixedRiskPolicy(-100)


def test_dynamic_risk_initial_distance(
    revision,
    timestamp
):

    lifecycle = AccountLifecycle.purchase(
        "dynamic_test",
        revision,
        timestamp,
        require_verified=False
    )

    policy = DrawdownRelativeRiskPolicy(
        fraction=Fraction(1, 5),

        maximum_risk_cents=50_000
    )

    assert policy.risk_cents(
        lifecycle.account
    ) == 20_000


def test_dynamic_risk_cap(
    revision,
    timestamp
):

    lifecycle = AccountLifecycle.purchase(
        "dynamic_test",
        revision,
        timestamp,
        require_verified=False
    )

    policy = DrawdownRelativeRiskPolicy(
        fraction=Fraction(1, 5),

        maximum_risk_cents=10_000
    )

    assert policy.risk_cents(
        lifecycle.account
    ) == 10_000


def test_dynamic_risk_reserve(
    revision,
    timestamp
):

    lifecycle = AccountLifecycle.purchase(
        "dynamic_test",
        revision,
        timestamp,
        require_verified=False
    )

    policy = DrawdownRelativeRiskPolicy(
        fraction=Fraction(1, 5),

        maximum_risk_cents=50_000,

        reserve_cents=20_000
    )

    assert policy.risk_cents(
        lifecycle.account
    ) == 16_000


def test_zero_risk_skips_opportunities(
    make_simulator
):

    simulator = make_simulator(
        replay([1, 1, 1]),

        evaluation_risk=0
    )

    result = simulator.run()

    assert result.opportunities_inspected == 3

    assert result.risk_policy_skips == 3

    assert result.opportunities_executed == 0

    assert result.lifecycle.total_trades == 0


# ==================================================
# Basic simulation outcomes
# ==================================================

def test_empty_source(make_simulator):

    simulator = make_simulator(
        replay()
    )

    result = simulator.run()

    assert result.sessions_consumed == 0

    assert result.net_cash_cents == -10_000

    assert (
        result.stop_reason
        is SimulationStopReason.SOURCE_EXHAUSTED
    )


def test_empty_session(make_simulator):

    simulator = make_simulator(
        replay([])
    )

    result = simulator.run()

    assert result.sessions_consumed == 1

    assert result.lifecycle.total_trades == 0


def test_horizon_reached(make_simulator):

    simulator = make_simulator(
        replay([0], [0], [0]),

        maximum_sessions=2
    )

    result = simulator.run()

    assert result.sessions_consumed == 2

    assert (
        result.stop_reason
        is SimulationStopReason.HORIZON_REACHED
    )


def test_evaluation_pass(make_simulator):

    simulator = make_simulator(
        replay([5]),

        mode=SimulationMode.EVALUATION_ONLY
    )

    result = simulator.run()

    assert result.lifecycle.evaluation_passed

    assert (
        result.lifecycle.status
        is AccountStatus.CLOSED
    )

    assert result.net_cash_cents == -10_000

    assert not result.lifecycle.reached_funded


def test_evaluation_failure(make_simulator):

    simulator = make_simulator(
        replay([-10], [20])
    )

    result = simulator.run()

    assert not result.lifecycle.evaluation_passed

    assert result.lifecycle.total_trades == 1

    assert result.sessions_consumed == 1

    assert (
        result.lifecycle.termination_reason
        is TerminationReason.DRAWDOWN
    )


def test_commission_reduces_profit(make_simulator):

    simulator = make_simulator(
        replay([5]),

        commission=500
    )

    result = simulator.run()

    assert not result.lifecycle.evaluation_passed

    assert result.lifecycle.trading_pnl_cents == 49_500


# ==================================================
# Complete lifecycle
# ==================================================

def test_full_lifecycle_payout(make_simulator):

    simulator = make_simulator(
        replay(
            [5],
            [10]
        )
    )

    result = simulator.run()

    assert result.lifecycle.evaluation_passed

    assert result.lifecycle.reached_funded

    assert result.lifecycle.payout_count == 1

    assert result.lifecycle.expenses_cents == 15_000

    assert (
        result.lifecycle.payout_revenue_cents
        == 90_000
    )

    assert result.net_cash_cents == 75_000

    assert result.profitable


def test_stage_specific_risk(make_simulator):

    simulator = make_simulator(
        replay(
            [5],
            [10]
        ),

        evaluation_risk=10_000,

        funded_risk=5000
    )

    result = simulator.run()

    assert result.lifecycle.evaluation_passed

    assert (
        result.lifecycle.payout_revenue_cents
        == 45_000
    )

    assert result.net_cash_cents == 30_000


def test_activation_disabled(make_simulator):

    simulator = make_simulator(
        replay(
            [5],
            [10]
        ),

        activate=False
    )

    result = simulator.run()

    assert result.lifecycle.evaluation_passed

    assert not result.lifecycle.reached_funded

    assert result.net_cash_cents == -10_000

    assert (
        result.lifecycle.status
        is AccountStatus.AWAITING_ACTIVATION
    )


def test_no_activation_without_remaining_data(
    make_simulator
):

    simulator = make_simulator(
        replay([5])
    )

    result = simulator.run()

    assert result.lifecycle.evaluation_passed

    assert not result.lifecycle.reached_funded

    assert result.lifecycle.expenses_cents == 10_000


def test_no_payout_policy(make_simulator):

    simulator = make_simulator(
        replay(
            [5],
            [10]
        ),

        payout_policy=NoPayoutPolicy()
    )

    result = simulator.run()

    assert result.lifecycle.reached_funded

    assert result.lifecycle.payout_count == 0

    assert result.net_cash_cents == -15_000


def test_buffer_payout_policy(make_simulator):

    simulator = make_simulator(
        replay(
            [5],
            [10]
        ),

        payout_policy=BufferPayoutPolicy(
            reserve_cents=150_000
        )
    )

    result = simulator.run()

    assert result.lifecycle.payout_count == 1

    assert (
        result.lifecycle.payout_revenue_cents
        == 45_000
    )

    assert result.net_cash_cents == 30_000


def test_first_payout_timestamp(
    make_simulator,
    timestamp
):

    simulator = make_simulator(
        replay(
            [5],
            [10]
        )
    )

    result = simulator.run()

    assert result.first_payout_at == (
        timestamp + timedelta(
            days=1,
            hours=6
        )
    )

    assert result.first_payout_elapsed_days == 1.25


# ==================================================
# Reset policies
# ==================================================

def test_reset_then_pass(make_simulator):

    simulator = make_simulator(
        replay(
            [-10],
            [5],
            [10]
        ),

        maximum_resets=1
    )

    result = simulator.run()

    assert result.lifecycle.evaluation_passed

    assert result.lifecycle.reset_count == 1

    assert result.lifecycle.evaluation_attempts == 2

    assert result.lifecycle.expenses_cents == 22_500

    assert result.net_cash_cents == 67_500


def test_reset_limit(make_simulator):

    simulator = make_simulator(
        replay(
            [-10],
            [-10],
            [10]
        ),

        maximum_resets=1
    )

    result = simulator.run()

    assert result.lifecycle.reset_count == 1

    assert result.lifecycle.evaluation_attempts == 2

    assert result.lifecycle.expenses_cents == 17_500

    assert not result.lifecycle.evaluation_passed


def test_no_reset_without_remaining_data(
    make_simulator
):

    simulator = make_simulator(
        replay([-10]),

        maximum_resets=1
    )

    result = simulator.run()

    assert result.lifecycle.reset_count == 0

    assert result.net_cash_cents == -10_000


# ==================================================
# Daily loss enforcement
# ==================================================

def test_daily_lock_skips_new_opportunities(
    make_simulator,
    revision
):

    updated = modify_stage(
        revision,

        "evaluation",

        daily_loss=DailyLossRules(
            amount=100,

            action=BreachAction.LOCK_SESSION
        )
    )

    simulator = make_simulator(
        replay(
            [-1, 5, 5],
            [1]
        ),

        custom_revision=updated
    )

    result = simulator.run()

    assert result.opportunities_executed == 2

    assert result.authorization_rejections == 2

    assert result.lifecycle.total_trades == 2

    assert result.lifecycle.trading_pnl_cents == 0


def test_intratrade_daily_lock_allows_trade_exit(
    make_simulator,
    revision
):

    updated = modify_stage(
        revision,

        "evaluation",

        daily_loss=DailyLossRules(
            amount=100,

            action=BreachAction.LOCK_SESSION
        )
    )

    source = ReplayOutcomeSource(
        (
            (
                TradeOpportunity(
                    Fraction(2),

                    intratrade_path_r=(
                        Fraction(-1),
                    )
                ),

                TradeOpportunity(
                    Fraction(1)
                )
            ),
        )
    )

    simulator = make_simulator(
        source,
        custom_revision=updated
    )

    result = simulator.run()

    assert result.opportunities_executed == 1

    assert result.authorization_rejections == 1

    assert result.lifecycle.total_trades == 1

    assert result.lifecycle.trading_pnl_cents == 20_000


# ==================================================
# Intratrade drawdown
# ==================================================

def test_intratrade_breach_prevents_winning_exit(
    make_simulator
):

    source = ReplayOutcomeSource(
        (
            (
                TradeOpportunity(
                    Fraction(20),

                    intratrade_path_r=(
                        Fraction(-10),
                    )
                ),
            ),
        )
    )

    simulator = make_simulator(source)

    result = simulator.run()

    assert result.opportunities_executed == 1

    assert result.lifecycle.total_trades == 0

    assert result.lifecycle.trading_pnl_cents == 0

    assert (
        result.lifecycle.termination_reason
        is TerminationReason.DRAWDOWN
    )


def test_intraday_trailing_path(
    make_simulator,
    revision
):

    updated = modify_stage(
        revision,

        "evaluation",

        drawdown=DrawdownRules(
            DrawdownType.TRAILING_INTRADAY,

            1000,

            reference=BalanceReference.EQUITY
        )
    )

    source = ReplayOutcomeSource(
        (
            (
                TradeOpportunity(
                    Fraction(15),

                    intratrade_path_r=(
                        Fraction(12),
                        Fraction(2)
                    )
                ),
            ),
        )
    )

    simulator = make_simulator(
        source,
        custom_revision=updated
    )

    result = simulator.run()

    assert (
        result.lifecycle.termination_reason
        is TerminationReason.DRAWDOWN
    )

    assert result.lifecycle.total_trades == 0


# ==================================================
# Reproducibility and strict mode
# ==================================================

def test_repeated_simulation_determinism(
    make_simulator
):

    source = BernoulliOutcomeSource(
        0.41,
        Fraction(38, 25),
        5
    )

    simulator = make_simulator(source)

    assert simulator.run(42) == simulator.run(42)


def test_strict_fast_equivalence(
    make_simulator
):

    source = BernoulliOutcomeSource(
        0.50,
        Fraction(2),
        5
    )

    strict = make_simulator(
        source,
        strict=True
    )

    fast = make_simulator(
        source,
        strict=False
    )

    for seed in range(10):

        assert strict.run(seed) == fast.run(seed)


def test_no_state_leakage(make_simulator):

    simulator = make_simulator(
        replay(
            [5],
            [10]
        )
    )

    first = simulator.run()

    second = simulator.run()

    assert first.net_cash_cents == 75_000

    assert first == second