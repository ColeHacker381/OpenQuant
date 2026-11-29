import pytest

from copy import deepcopy
from dataclasses import replace, FrozenInstanceError
from datetime import timedelta
from fractions import Fraction
from types import SimpleNamespace

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from openquant.propfirm.validation import (
    SimulationMode
)

from openquant.simulation.enums import (
    AccountStage
)

from openquant.simulation.outcomes import (
    TradeOpportunity,
    ReplayOutcomeSource
)

from openquant.simulation.policies import (
    SessionTradingPolicy,
    StageSessionPolicies,
    SessionStopReason
)

from openquant.simulation.capabilities import (
    SimulationCapabilityError
)

from openquant.research import (
    SeedPlan,
    MonteCarloConfig,
    MonteCarloRunner
)


# ==================================================
# Fixtures and helpers
# ==================================================

@pytest.fixture
def simulator():

    base = build_simulator(
        build_revision(),

        evaluation_risk=100,

        funded_risk=150
    )

    return replace(
        base,

        config=replace(
            base.config,

            maximum_sessions=10,

            strict=False
        )
    )


@pytest.fixture
def runner(simulator):

    return MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=20,

            base_seed=42,

            allow_approximations=True
        )
    )


def account_snapshot(
    trades=0,
    pnl=0
):

    return SimpleNamespace(
        session_trade_count=trades,

        session_realized_pnl_cents=pnl
    )


def replay(*sessions):

    return ReplayOutcomeSource(
        history=tuple(
            tuple(
                TradeOpportunity(
                    Fraction(value)
                )

                for value in session
            )

            for session in sessions
        )
    )


# ==================================================
# Session policy configuration
# ==================================================

@pytest.mark.parametrize(
    "name",
    [
        "maximum_trades",
        "profit_target_cents",
        "loss_limit_cents"
    ]
)
@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5, "100"]
)
def test_invalid_session_policy(name, value):

    with pytest.raises(ValueError):

        SessionTradingPolicy(
            **{name: value}
        )


def test_unrestricted_session_policy():

    policy = SessionTradingPolicy()

    account = account_snapshot(
        trades=100,
        pnl=-100_000
    )

    assert policy.allows_trade(account)

    assert policy.stop_reason(account) is None


def test_session_policy_immutable():

    policy = SessionTradingPolicy(
        maximum_trades=1
    )

    with pytest.raises(FrozenInstanceError):

        policy.maximum_trades = 2


# ==================================================
# Session policy boundaries
# ==================================================

def test_trade_limit_boundary():

    policy = SessionTradingPolicy(
        maximum_trades=2
    )

    assert policy.allows_trade(
        account_snapshot(trades=1)
    )

    assert not policy.allows_trade(
        account_snapshot(trades=2)
    )

    assert policy.stop_reason(
        account_snapshot(trades=2)
    ) is SessionStopReason.TRADE_LIMIT


def test_profit_target_boundary():

    policy = SessionTradingPolicy(
        profit_target_cents=30_000
    )

    assert policy.allows_trade(
        account_snapshot(pnl=29_999)
    )

    assert policy.stop_reason(
        account_snapshot(pnl=30_000)
    ) is SessionStopReason.PROFIT_TARGET


def test_profit_target_overshoot():

    policy = SessionTradingPolicy(
        profit_target_cents=30_000
    )

    assert not policy.allows_trade(
        account_snapshot(pnl=50_000)
    )


def test_loss_limit_boundary():

    policy = SessionTradingPolicy(
        loss_limit_cents=20_000
    )

    assert policy.allows_trade(
        account_snapshot(pnl=-19_999)
    )

    assert policy.stop_reason(
        account_snapshot(pnl=-20_000)
    ) is SessionStopReason.LOSS_LIMIT


def test_loss_limit_overshoot():

    policy = SessionTradingPolicy(
        loss_limit_cents=20_000
    )

    assert not policy.allows_trade(
        account_snapshot(pnl=-30_000)
    )


def test_multiple_stop_conditions():

    policy = SessionTradingPolicy(
        maximum_trades=2,

        profit_target_cents=30_000
    )

    account = account_snapshot(
        trades=2,
        pnl=40_000
    )

    # Trade limit has diagnostic precedence
    # when multiple limits are met.

    assert policy.stop_reason(
        account
    ) is SessionStopReason.TRADE_LIMIT


def test_stage_specific_session_policies():

    evaluation = SessionTradingPolicy(
        maximum_trades=1
    )

    funded = SessionTradingPolicy(
        maximum_trades=2
    )

    live = SessionTradingPolicy(
        maximum_trades=3
    )

    policies = StageSessionPolicies(
        evaluation=evaluation,

        funded=funded,

        live=live
    )

    assert policies.for_stage(
        AccountStage.EVALUATION
    ) is evaluation

    assert policies.for_stage(
        AccountStage.FUNDED
    ) is funded

    assert policies.for_stage(
        AccountStage.LIVE
    ) is live


# ==================================================
# Session policy integration
# ==================================================

def test_maximum_one_trade_per_session(
    simulator
):

    candidate = replace(
        simulator,

        source=replay(
            [1, 1, 1, 1, 1]
        ),

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=1
            )
        )
    )

    result = candidate.run()

    assert result.lifecycle.total_trades == 1

    assert result.session_policy_skips == 4

    assert (
        result.sessions_stopped_by_trade_limit
        == 1
    )


def test_trade_limit_resets_next_session(
    simulator
):

    candidate = replace(
        simulator,

        source=replay(
            [1, 1, 1],

            [1, 1, 1],

            [1, 1, 1]
        ),

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=1
            )
        )
    )

    result = candidate.run()

    assert result.lifecycle.total_trades == 3

    assert result.sessions_consumed == 3

    assert result.session_policy_skips == 6

    assert (
        result.sessions_stopped_by_trade_limit
        == 3
    )


def test_daily_profit_target_integration(
    simulator
):

    candidate = replace(
        simulator,

        source=replay(
            [2, 2, 2]
        ),

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                profit_target_cents=19_500
            )
        )
    )

    result = candidate.run()

    # $200 gross profit minus $5 commission.

    assert result.lifecycle.trading_pnl_cents == 19_500

    assert result.lifecycle.total_trades == 1

    assert result.session_policy_skips == 2

    assert (
        result.sessions_stopped_by_profit_target
        == 1
    )


def test_profit_target_uses_net_profit(
    simulator
):

    candidate = replace(
        simulator,

        source=replay(
            [2, 2, 2]
        ),

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                profit_target_cents=20_000
            )
        )
    )

    result = candidate.run()

    # The first trade earns $195 net.
    # A $200 objective therefore permits
    # another trade.

    assert result.lifecycle.total_trades == 2

    assert result.lifecycle.trading_pnl_cents == 39_000


def test_daily_loss_policy_integration(
    simulator
):

    candidate = replace(
        simulator,

        source=replay(
            [-1, 2, 2]
        ),

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                loss_limit_cents=10_000
            )
        )
    )

    result = candidate.run()

    assert result.lifecycle.total_trades == 1

    assert result.lifecycle.trading_pnl_cents == -10_500

    assert result.session_policy_skips == 2

    assert (
        result.sessions_stopped_by_loss_limit
        == 1
    )


def test_daily_loss_policy_resets(
    simulator
):

    candidate = replace(
        simulator,

        source=replay(
            [-1, 2],

            [-1, 2]
        ),

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                loss_limit_cents=10_000
            )
        )
    )

    result = candidate.run()

    assert result.lifecycle.total_trades == 2

    assert result.lifecycle.trading_pnl_cents == -21_000

    assert (
        result.sessions_stopped_by_loss_limit
        == 2
    )


def test_voluntary_stop_preserves_counter_invariant(
    simulator
):

    candidate = replace(
        simulator,

        source=replay(
            [1, 1, 1, 1, 1]
        ),

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=2
            )
        )
    )

    result = candidate.run()

    assert result.opportunities_inspected == (
        result.opportunities_executed

        + result.authorization_rejections

        + result.risk_policy_skips
    )

    assert result.session_policy_skips == 3


def test_default_session_policy_unchanged(
    simulator
):

    explicit = replace(
        simulator,

        session_policies=StageSessionPolicies()
    )

    for seed in range(10):

        assert (
            simulator.run(seed)
            == explicit.run(seed)
        )


# ==================================================
# Seed plans
# ==================================================

def test_seed_plan():

    plan = SeedPlan(
        base_seed=42,

        trial_count=5
    )

    assert list(plan) == [
        42, 43, 44, 45, 46
    ]


def test_seed_for():

    plan = SeedPlan(
        base_seed=100,

        trial_count=10
    )

    assert plan.seed_for(0) == 100

    assert plan.seed_for(9) == 109


@pytest.mark.parametrize(
    "index",
    [-1, 10]
)
def test_seed_index_out_of_range(index):

    plan = SeedPlan(
        trial_count=10
    )

    with pytest.raises(IndexError):

        plan.seed_for(index)


@pytest.mark.parametrize(
    "count",
    [0, -1]
)
def test_invalid_seed_count(count):

    with pytest.raises(ValueError):

        SeedPlan(
            trial_count=count
        )


def test_boolean_trial_count_rejected():

    with pytest.raises(TypeError):

        SeedPlan(
            trial_count=True
        )


def test_negative_base_seed_rejected():

    with pytest.raises(ValueError):

        SeedPlan(
            base_seed=-1
        )


def test_seed_overlap():

    first = SeedPlan(
        base_seed=42,
        trial_count=100
    )

    second = SeedPlan(
        base_seed=100,
        trial_count=100
    )

    assert first.overlaps(second)

    assert second.overlaps(first)


def test_disjoint_seed_plans():

    search = SeedPlan(
        base_seed=42,
        trial_count=100
    )

    confirmation = search.next_plan(500)

    assert confirmation.base_seed == 142

    assert confirmation.trial_count == 500

    assert not search.overlaps(confirmation)

    assert not (
        set(search)
        & set(confirmation)
    )


# ==================================================
# Monte Carlo configuration
# ==================================================

def test_default_config():

    config = MonteCarloConfig()

    assert config.trials == 1000

    assert config.base_seed == 42

    assert not config.allow_approximations


def test_invalid_trial_count():

    with pytest.raises(ValueError):

        MonteCarloConfig(
            trials=0
        )


def test_invalid_approximation_flag():

    with pytest.raises(TypeError):

        MonteCarloConfig(
            allow_approximations=1
        )


# ==================================================
# Preflight
# ==================================================

def test_preflight_metadata(runner):

    metadata = runner.preflight()

    assert metadata.firm_name == (
        runner.simulator.revision.firm.name
    )

    assert metadata.revision_fingerprint == (
        runner.simulator.revision.fingerprint
    )

    assert metadata.experiment_config == (
        runner.config
    )

    assert metadata.capability_report.supported

    assert (
        metadata.capability_report.has_approximations
    )


def test_approximations_must_be_acknowledged(
    runner
):

    candidate = replace(
        runner,

        config=replace(
            runner.config,

            allow_approximations=False
        )
    )

    with pytest.raises(
        SimulationCapabilityError
    ):

        candidate.run()


def test_streaming_also_requires_preflight(
    runner
):

    candidate = replace(
        runner,

        config=replace(
            runner.config,

            allow_approximations=False
        )
    )

    with pytest.raises(
        SimulationCapabilityError
    ):

        next(candidate.iter_trials())


# ==================================================
# Monte Carlo execution
# ==================================================

def test_experiment_trial_count(runner):

    result = runner.run()

    assert result.trial_count == 20

    assert len(result.trials) == 20

    assert len(result.simulations) == 20


def test_trial_seeds(runner):

    result = runner.run()

    assert [
        trial.seed
        for trial in result.trials
    ] == list(range(42, 62))


def test_trial_indices(runner):

    result = runner.run()

    assert [
        trial.trial_index
        for trial in result.trials
    ] == list(range(20))


def test_unique_account_ids(runner):

    result = runner.run()

    identifiers = {
        trial.simulation.lifecycle.account_id

        for trial in result.trials
    }

    assert len(identifiers) == 20


def test_runner_matches_direct_simulation(
    runner
):

    result = runner.run()

    for trial in result.trials:

        direct = runner.simulator.run(
            seed=trial.seed,

            account_id=(
                trial.simulation.lifecycle.account_id
            )
        )

        assert trial.simulation == direct


def test_experiment_reproducibility(
    runner
):

    first = runner.run()

    second = runner.run()

    assert first == second


def test_streaming_retained_equivalence(
    runner
):

    streaming = tuple(
        runner.iter_trials()
    )

    retained = runner.run()

    assert streaming == retained.trials


def test_runtime_excluded_from_equality(
    runner
):

    result = runner.run()

    modified = replace(
        result,

        elapsed_seconds=(
            result.elapsed_seconds + 100
        )
    )

    assert modified == result


def test_progress_callback(runner):

    updates = []

    def on_progress(completed, total):

        updates.append((
            completed,
            total
        ))

    result = runner.run(
        on_progress=on_progress
    )

    assert result.trial_count == 20

    assert updates == [
        (index, 20)

        for index in range(1, 21)
    ]


def test_trial_cash_conservation(runner):

    for trial in runner.iter_trials():

        result = trial.simulation.lifecycle

        assert trial.net_cash_cents == (
            result.cash_received_cents
            - result.expenses_cents
        )


def test_configuration_not_mutated(runner):

    before = deepcopy(runner)

    runner.run()

    assert runner == before


def test_strict_fast_monte_carlo_equivalence(
    runner
):

    strict_simulator = replace(
        runner.simulator,

        config=replace(
            runner.simulator.config,

            strict=True
        )
    )

    strict_runner = replace(
        runner,

        simulator=strict_simulator
    )

    fast = runner.run()

    strict = strict_runner.run()

    # Metadata correctly differs in strict mode.
    # Individual financial outcomes must not.

    assert fast.trials == strict.trials


def test_common_seeds_across_policies(
    runner
):

    updated = replace(
        runner.simulator,

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=1
            )
        )
    )

    alternative = replace(
        runner,

        simulator=updated
    )

    control_result = runner.run()

    alternative_result = alternative.run()

    assert [
        trial.seed
        for trial in control_result.trials
    ] == [
        trial.seed
        for trial in alternative_result.trials
    ]


# ==================================================
# Reference experiment regression
# ==================================================

@pytest.mark.slow
def test_phase_two_reference_experiment():

    simulator = build_simulator(
        build_revision(),

        evaluation_risk=100,

        funded_risk=150
    )

    runner = MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=1000,

            base_seed=42,

            allow_approximations=True
        )
    )

    result = runner.run()

    assert result.trial_count == 1000

    assert sum(
        trial.net_cash_cents
        for trial in result.trials
    ) == -1_595_840

    assert sum(
        trial.simulation.lifecycle.total_trades
        for trial in result.trials
    ) == 78_445

    assert sum(
        trial.simulation.sessions_consumed
        for trial in result.trials
    ) == 16_117

    assert sum(
        trial.simulation.session_policy_skips
        for trial in result.trials
    ) == 0