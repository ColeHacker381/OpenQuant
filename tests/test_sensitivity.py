import pytest

from dataclasses import replace
from fractions import Fraction

from scripts.experiment_sensitivity import (
    build_reference_simulator,
    build_factory,
    build_scenarios
)

from openquant.research import (
    MarketAssumptions,
    SensitivityScenario,
    SensitivityRunner,
    MonteCarloConfig,
    MonteCarloRunner,
    gross_expectancy_r,
    net_trade_expectancy_cents,
    break_even_win_probability
)

from openquant.simulation.enums import AccountStage


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def assumptions():

    return MarketAssumptions()


@pytest.fixture
def simulator():

    base = build_reference_simulator()

    return replace(
        base,
        config=replace(
            base.config,
            maximum_sessions=20,
            strict=False
        )
    )


@pytest.fixture
def factory(simulator):

    return build_factory(simulator)


@pytest.fixture
def runner(assumptions, factory):

    return SensitivityRunner(
        reference=SensitivityScenario(
            "Reference",
            assumptions
        ),

        scenarios=(
            SensitivityScenario(
                "Higher win rate",
                replace(
                    assumptions,
                    win_probability=0.45
                )
            ),

            SensitivityScenario(
                "Higher commission",
                replace(
                    assumptions,
                    commission_cents=1000
                )
            )
        ),

        factory=factory,

        config=MonteCarloConfig(
            trials=30,
            base_seed=42,
            allow_approximations=True
        ),

        funded_drawdown_cents=100_000
    )


# ==================================================
# Assumption validation
# ==================================================

def test_default_assumptions(assumptions):

    assert assumptions.win_probability == 0.41

    assert assumptions.reward_risk == Fraction(38, 25)

    assert assumptions.commission_cents == 500

    assert assumptions.opportunities_per_session == 5

    assert assumptions.evaluation_fee_cents == 10_000


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, True, float("nan"), float("inf")]
)
def test_invalid_win_probability(value):

    with pytest.raises(ValueError):

        MarketAssumptions(
            win_probability=value
        )


@pytest.mark.parametrize(
    "value",
    [0, -1, 1.52, Fraction(0), Fraction(-1)]
)
def test_invalid_reward_risk(value):

    with pytest.raises(ValueError):

        MarketAssumptions(
            reward_risk=value
        )


@pytest.mark.parametrize(
    "field",
    ["commission_cents", "evaluation_fee_cents"]
)
@pytest.mark.parametrize(
    "value",
    [-1, True, 1.5, "500"]
)
def test_invalid_cost(field, value):

    with pytest.raises(ValueError):

        MarketAssumptions(
            **{field: value}
        )


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5]
)
def test_invalid_opportunity_count(value):

    with pytest.raises(ValueError):

        MarketAssumptions(
            opportunities_per_session=value
        )


def test_probability_boundaries():

    assert MarketAssumptions(
        win_probability=0
    ).win_probability == 0

    assert MarketAssumptions(
        win_probability=1
    ).win_probability == 1


# ==================================================
# Economic calculations
# ==================================================

def test_reference_gross_expectancy(assumptions):

    assert gross_expectancy_r(
        assumptions
    ) == pytest.approx(0.0332)


def test_reference_evaluation_expectancy(assumptions):

    assert net_trade_expectancy_cents(
        assumptions,
        30_000
    ) == pytest.approx(496)


def test_reference_funded_expectancy(assumptions):

    assert net_trade_expectancy_cents(
        assumptions,
        40_000
    ) == pytest.approx(828)


def test_zero_probability_expectancy(assumptions):

    changed = replace(
        assumptions,
        win_probability=0
    )

    assert net_trade_expectancy_cents(
        changed,
        30_000
    ) == -30_500


def test_certain_win_expectancy(assumptions):

    changed = replace(
        assumptions,
        win_probability=1
    )

    assert net_trade_expectancy_cents(
        changed,
        30_000
    ) == 45_100


def test_commission_effect(assumptions):

    changed = replace(
        assumptions,
        commission_cents=1000
    )

    original = net_trade_expectancy_cents(
        assumptions,
        40_000
    )

    updated = net_trade_expectancy_cents(
        changed,
        40_000
    )

    assert updated - original == pytest.approx(-500)


def test_break_even_probability(assumptions):

    probability = break_even_win_probability(
        assumptions,
        40_000
    )

    assert probability == pytest.approx(
        40_500 / 100_800
    )


def test_break_even_expectancy_identity(assumptions):

    probability = break_even_win_probability(
        assumptions,
        40_000
    )

    changed = replace(
        assumptions,
        win_probability=probability
    )

    assert net_trade_expectancy_cents(
        changed,
        40_000
    ) == pytest.approx(0, abs=1e-8)


def test_reward_rounding():

    assumptions = MarketAssumptions(
        win_probability=1,
        reward_risk=Fraction(3, 2),
        commission_cents=0
    )

    assert net_trade_expectancy_cents(
        assumptions,
        101
    ) == 151


@pytest.mark.parametrize(
    "risk",
    [0, -1, True, 100.5]
)
def test_invalid_risk(assumptions, risk):

    with pytest.raises(ValueError):

        net_trade_expectancy_cents(
            assumptions,
            risk
        )

    with pytest.raises(ValueError):

        break_even_win_probability(
            assumptions,
            risk
        )


# ==================================================
# Scenario generation
# ==================================================

def test_smoke_scenarios(assumptions):

    scenarios = build_scenarios(
        assumptions,
        smoke=True
    )

    assert len(scenarios) == 8


def test_standard_scenario_count(assumptions):

    scenarios = build_scenarios(
        assumptions
    )

    assert len(scenarios) == 33


def test_reference_not_duplicated(assumptions):

    scenarios = build_scenarios(
        assumptions
    )

    assert all(
        scenario.assumptions != assumptions
        for scenario in scenarios
    )


def test_unique_scenario_names(assumptions):

    scenarios = build_scenarios(
        assumptions,
        joint=True
    )

    names = [
        scenario.name
        for scenario in scenarios
    ]

    assert len(names) == len(set(names))


def test_unique_assumption_sets(assumptions):

    scenarios = build_scenarios(
        assumptions,
        joint=True
    )

    values = [
        scenario.assumptions
        for scenario in scenarios
    ]

    assert len(values) == len(set(values))


def test_joint_adds_scenarios(assumptions):

    ordinary = build_scenarios(
        assumptions
    )

    joint = build_scenarios(
        assumptions,
        joint=True
    )

    assert len(joint) > len(ordinary)


def test_invalid_scenario_name(assumptions):

    with pytest.raises(ValueError):

        SensitivityScenario(
            "",
            assumptions
        )


# ==================================================
# Simulator factory
# ==================================================

def test_factory_preserves_risk_policy(
    simulator,
    factory,
    assumptions
):

    changed = factory(
        replace(
            assumptions,
            win_probability=0.50
        )
    )

    assert changed.risk_policies == (
        simulator.risk_policies
    )


def test_factory_preserves_session_policy(
    simulator,
    factory,
    assumptions
):

    changed = factory(
        replace(
            assumptions,
            win_probability=0.50
        )
    )

    assert changed.session_policies == (
        simulator.session_policies
    )

    assert changed.session_policies.for_stage(
        AccountStage.EVALUATION
    ).maximum_trades == 1

    assert changed.session_policies.for_stage(
        AccountStage.FUNDED
    ).maximum_trades is None


def test_factory_preserves_payout_policy(
    simulator,
    factory,
    assumptions
):

    changed = factory(
        replace(
            assumptions,
            win_probability=0.50
        )
    )

    assert changed.payout_policy == (
        simulator.payout_policy
    )


def test_factory_changes_outcome_source(
    factory,
    assumptions
):

    changed = factory(
        replace(
            assumptions,

            win_probability=0.45,

            reward_risk=Fraction(2),

            opportunities_per_session=3
        )
    )

    assert changed.source.win_probability == 0.45

    assert changed.source.reward_risk == Fraction(2)

    assert changed.source.trades_per_session == 3


def test_factory_changes_commission(
    factory,
    assumptions
):

    changed = factory(
        replace(
            assumptions,
            commission_cents=1500
        )
    )

    assert changed.config.commission_cents == 1500


def test_factory_changes_purchase_fee(
    factory,
    assumptions
):

    changed = factory(
        replace(
            assumptions,
            evaluation_fee_cents=15_000
        )
    )

    assert (
        changed.revision.firm.ruleset
        .evaluation.fees.purchase
    ) == 150


def test_factory_does_not_modify_reference(
    simulator,
    factory,
    assumptions
):

    original = (
        simulator.revision.firm.ruleset
        .evaluation.fees.purchase
    )

    factory(
        replace(
            assumptions,
            evaluation_fee_cents=15_000
        )
    )

    assert (
        simulator.revision.firm.ruleset
        .evaluation.fees.purchase
    ) == original


def test_reference_factory_equivalence(
    simulator,
    factory,
    assumptions
):

    candidate = factory(assumptions)

    for seed in range(10):

        assert candidate.run(seed) == (
            simulator.run(seed)
        )


# ==================================================
# Exact fee sensitivity regression
# ==================================================

def test_purchase_fee_cash_identity(
    factory,
    assumptions
):

    reference = factory(assumptions)

    expensive = factory(
        replace(
            assumptions,
            evaluation_fee_cents=15_000
        )
    )

    for seed in range(20):

        first = reference.run(seed)

        second = expensive.run(seed)

        assert second.net_cash_cents == (
            first.net_cash_cents - 5000
        )

        assert second.lifecycle.expenses_cents == (
            first.lifecycle.expenses_cents + 5000
        )

        assert second.lifecycle.total_trades == (
            first.lifecycle.total_trades
        )

        assert second.lifecycle.evaluation_passed == (
            first.lifecycle.evaluation_passed
        )

        assert second.lifecycle.payout_revenue_cents == (
            first.lifecycle.payout_revenue_cents
        )


# ==================================================
# Sensitivity execution
# ==================================================

def test_sensitivity_trial_count(runner):

    result = runner.run()

    assert len(result.scenarios) == 2

    assert result.total_trials == 90


def test_common_seed_plans(runner):

    result = runner.run()

    for scenario in result.scenarios:

        assert scenario.seed_plan == (
            result.reference.seed_plan
        )


def test_reference_matches_direct_experiment(runner):

    result = runner.run()

    direct = MonteCarloRunner(
        simulator=runner.factory(
            runner.reference.assumptions
        ),

        config=runner.config
    ).run()

    expected = sum(
        trial.net_cash_cents
        for trial in direct.trials
    ) / direct.trial_count

    assert result.reference.cash_ev_cents == expected


def test_sensitivity_reproducibility(runner):

    assert runner.run() == runner.run()


def test_sensitivity_progress(runner):

    updates = []

    result = runner.run(
        on_progress=lambda name, completed, total:
            updates.append(
                (name, completed, total)
            )
    )

    assert len(updates) == 3

    assert updates[0] == (
        "Reference", 1, 3
    )

    assert updates[-1] == (
        "Higher commission", 3, 3
    )


def test_delta_from_reference(runner):

    result = runner.run()

    for scenario in result.scenarios:

        assert result.delta_from_reference_cents(
            scenario
        ) == (
            scenario.cash_ev_cents
            - result.reference.cash_ev_cents
        )


def test_worst_scenario(runner):

    result = runner.run()

    assert result.worst_scenario.cash_ev_cents == min(
        item.cash_ev_cents
        for item in result.scenarios
    )


def test_scenario_classification(runner):

    result = runner.run()

    for scenario in (
        result.reference,
        *result.scenarios
    ):

        interval = scenario.cash_interval

        if interval.lower > 0:

            assert scenario.classification == "positive_ev"

        elif interval.upper < 0:

            assert scenario.classification == "negative_ev"

        else:

            assert scenario.classification == "inconclusive"


def test_duplicate_scenario_names(runner):

    with pytest.raises(ValueError):

        replace(
            runner,

            scenarios=(
                runner.scenarios[0],
                runner.scenarios[0]
            )
        )


def test_empty_scenarios(runner):

    with pytest.raises(ValueError):

        replace(
            runner,
            scenarios=()
        )


def test_single_trial_rejected(runner):

    with pytest.raises(ValueError):

        replace(
            runner,

            config=replace(
                runner.config,
                trials=1
            )
        )


def test_factory_failure_propagates(runner):

    def invalid_factory(assumptions):

        raise RuntimeError("Invalid scenario")

    candidate = replace(
        runner,
        factory=invalid_factory
    )

    with pytest.raises(
        RuntimeError,
        match="Invalid scenario"
    ):

        candidate.run()


# ==================================================
# Positive-EV reference regression
# ==================================================

@pytest.mark.slow
def test_optimized_reference_regression():

    simulator = build_reference_simulator()

    experiment = MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=10_000,
            base_seed=1_007_250,
            allow_approximations=True
        )
    ).run()

    assert sum(
        trial.net_cash_cents
        for trial in experiment.trials
    ) == 103_704_780

    assert sum(
        trial.simulation.lifecycle.reached_funded
        for trial in experiment.trials
    ) == 3610

    assert sum(
        trial.simulation.lifecycle.received_payout
        for trial in experiment.trials
    ) == 815

    assert sum(
        trial.simulation.lifecycle.total_trades
        for trial in experiment.trials
    ) == 206_261

    assert sum(
        trial.simulation.sessions_consumed
        for trial in experiment.trials
    ) == 120_699