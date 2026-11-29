import pytest

from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from openquant.simulation.outcomes import (
    BernoulliOutcomeSource,
    ReplayOutcomeSource,
    TradeOpportunity
)

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies
)

from openquant.research import (
    ParameterAxis,
    ParameterCandidate,
    ParameterSpace,
    ParameterSearch,
    SearchStage,
    SearchConfig,
    SearchObjective,
    SearchConstraints,
    ConfirmationStatus,
    CandidateEvaluation,
    BootstrapConfig,
    SeedPlan
)

from openquant.research.optimization import (
    objective_score,
    rank_evaluations
)

from openquant.research.uncertainty import (
    normal_mean_interval
)


# ==================================================
# Fixtures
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
def space():

    return ParameterSpace(
        axes=(
            ParameterAxis(
                "evaluation_risk",
                (100, 200, 300)
            ),

            ParameterAxis(
                "funded_risk",
                (100, 150)
            )
        )
    )


@pytest.fixture
def factory(simulator):

    def create(candidate):

        values = candidate.as_dict()

        return replace(
            simulator,

            risk_policies=StageRiskPolicies(
                evaluation=FixedRiskPolicy(
                    values["evaluation_risk"] * 100
                ),

                funded=FixedRiskPolicy(
                    values["funded_risk"] * 100
                ),

                live=simulator.risk_policies.live
            )
        )

    return create


@pytest.fixture
def search_config():

    return SearchConfig(
        stages=(
            SearchStage("screening", 10, 3),
            SearchStage("selection", 20, 1)
        ),

        confirmation_trials=30,

        base_seed=5000,

        allow_approximations=True,

        bootstrap=BootstrapConfig(
            resamples=200,
            seed=42
        )
    )


@pytest.fixture
def search(space, factory, search_config):

    return ParameterSearch(
        space=space,
        factory=factory,
        config=search_config,
        funded_drawdown_cents=100_000
    )


# ==================================================
# Parameter axes
# ==================================================

def test_parameter_axis():

    axis = ParameterAxis(
        "risk",
        (100, 200, 300)
    )

    assert axis.name == "risk"

    assert axis.values == (
        100, 200, 300
    )


@pytest.mark.parametrize(
    "name",
    ["", " ", None]
)
def test_invalid_axis_name(name):

    with pytest.raises(ValueError):

        ParameterAxis(
            name,
            (100,)
        )


def test_empty_axis():

    with pytest.raises(ValueError):

        ParameterAxis(
            "risk",
            ()
        )


def test_duplicate_axis_values():

    with pytest.raises(ValueError):

        ParameterAxis(
            "risk",
            (100, 100)
        )


def test_nonfinite_parameter():

    with pytest.raises(ValueError):

        ParameterAxis(
            "risk",
            (float("nan"),)
        )


def test_unsupported_parameter_type():

    with pytest.raises(TypeError):

        ParameterAxis(
            "risk",
            (object(),)
        )


def test_optional_parameter():

    axis = ParameterAxis(
        "daily_target",
        (None, 300)
    )

    assert axis.values[0] is None


# ==================================================
# Parameter space
# ==================================================

def test_space_size(space):

    assert space.size == 6


def test_candidate_count(space):

    candidates = tuple(
        space.candidates()
    )

    assert len(candidates) == 6


def test_deterministic_candidate_generation(space):

    assert tuple(space.candidates()) == tuple(
        space.candidates()
    )


def test_candidate_ids(space):

    candidates = tuple(
        space.candidates()
    )

    assert [
        candidate.candidate_id
        for candidate in candidates
    ] == list(range(6))


def test_cartesian_product(space):

    actual = {
        (
            candidate.get("evaluation_risk"),
            candidate.get("funded_risk")
        )
        for candidate in space.candidates()
    }

    expected = {
        (evaluation, funded)

        for evaluation in (100, 200, 300)

        for funded in (100, 150)
    }

    assert actual == expected


def test_candidate_dictionary():

    candidate = ParameterCandidate(
        candidate_id=0,
        parameters=(
            ("risk", 100),
            ("target", None)
        )
    )

    assert candidate.as_dict() == {
        "risk": 100,
        "target": None
    }


def test_candidate_dictionary_independent():

    candidate = ParameterCandidate(
        candidate_id=0,
        parameters=(("risk", 100),)
    )

    values = candidate.as_dict()

    values["risk"] = 500

    assert candidate.get("risk") == 100


def test_duplicate_axis_names():

    with pytest.raises(ValueError):

        ParameterSpace(
            axes=(
                ParameterAxis("risk", (100,)),
                ParameterAxis("risk", (200,))
            )
        )


def test_empty_parameter_space():

    with pytest.raises(ValueError):

        ParameterSpace(axes=())


# ==================================================
# Search configuration
# ==================================================

@pytest.mark.parametrize(
    "trials",
    [0, 1, -1, True]
)
def test_invalid_stage_trials(trials):

    with pytest.raises(ValueError):

        SearchStage(
            "screening",
            trials,
            1
        )


@pytest.mark.parametrize(
    "keep",
    [0, -1, True]
)
def test_invalid_stage_keep(keep):

    with pytest.raises(ValueError):

        SearchStage(
            "screening",
            100,
            keep
        )


def test_decreasing_trial_counts():

    with pytest.raises(ValueError):

        SearchConfig(
            stages=(
                SearchStage("first", 100, 5),
                SearchStage("second", 50, 1)
            )
        )


def test_increasing_survivor_counts():

    with pytest.raises(ValueError):

        SearchConfig(
            stages=(
                SearchStage("first", 100, 2),
                SearchStage("second", 200, 3),
                SearchStage("third", 300, 1)
            )
        )


def test_final_stage_requires_one_candidate():

    with pytest.raises(ValueError):

        SearchConfig(
            stages=(
                SearchStage("selection", 100, 2),
            )
        )


def test_confirmation_seed_plan(search_config):

    plan = search_config.confirmation_seed_plan

    assert plan.base_seed == 5030

    assert plan.trial_count == 30


def test_candidate_limit(search):

    with pytest.raises(ValueError):

        replace(
            search,
            config=replace(
                search.config,
                maximum_candidates=2
            )
        )


# ==================================================
# Objective and constraint fixtures
# ==================================================

@pytest.fixture
def example_stats():

    return SimpleNamespace(
        economics=SimpleNamespace(
            expected_net_cash_cents=2500,
            return_on_expenses=0.25
        ),

        funding=SimpleNamespace(
            activation_probability=0.40,
            cost_per_funded_account_cents=30_000
        ),

        payouts=SimpleNamespace(
            payout_probability=0.15
        ),

        downside=SimpleNamespace(
            loss_probability=0.85
        ),

        efficiency=SimpleNamespace(
            cash_per_session_cents=100,
            cash_per_opportunity_cents=25
        )
    )


# ==================================================
# Objectives
# ==================================================

@pytest.mark.parametrize(
    "objective,expected",
    [
        (SearchObjective.CASH_EV, 2500),

        (SearchObjective.RETURN_ON_EXPENSES, 0.25),

        (SearchObjective.FUNDING_PROBABILITY, 0.40),

        (SearchObjective.CASH_PER_SESSION, 100),

        (SearchObjective.CASH_PER_OPPORTUNITY, 25)
    ]
)
def test_objective_score(
    example_stats,
    objective,
    expected
):

    interval = normal_mean_interval(
        [1000, 2000, 3000]
    )

    assert objective_score(
        example_stats,
        objective,
        interval
    ) == expected


def test_lower_bound_objective(example_stats):

    interval = normal_mean_interval(
        [1000, 2000, 3000]
    )

    assert objective_score(
        example_stats,
        SearchObjective.CASH_EV_LOWER_BOUND,
        interval
    ) == interval.lower


def test_undefined_objective(example_stats):

    example_stats.efficiency.cash_per_session_cents = None

    interval = normal_mean_interval(
        [1000, 2000]
    )

    assert objective_score(
        example_stats,
        SearchObjective.CASH_PER_SESSION,
        interval
    ) is None


# ==================================================
# Constraints
# ==================================================

def test_unrestricted_constraints(example_stats):

    assert SearchConstraints().violations(
        example_stats
    ) == ()


def test_constraints_exact_boundaries(example_stats):

    constraints = SearchConstraints(
        minimum_funding_probability=0.40,
        minimum_payout_probability=0.15,
        maximum_acquisition_cost_cents=30_000,
        maximum_loss_probability=0.85,
        minimum_cash_ev_cents=2500
    )

    assert constraints.violations(
        example_stats
    ) == ()


def test_constraint_violations(example_stats):

    constraints = SearchConstraints(
        minimum_funding_probability=0.50,
        minimum_payout_probability=0.20,
        maximum_acquisition_cost_cents=20_000,
        maximum_loss_probability=0.50,
        minimum_cash_ev_cents=5000
    )

    assert set(
        constraints.violations(example_stats)
    ) == {
        "funding_probability",
        "payout_probability",
        "acquisition_cost",
        "loss_probability",
        "cash_ev"
    }


def test_undefined_acquisition_cost(example_stats):

    example_stats.funding.cost_per_funded_account_cents = None

    constraints = SearchConstraints(
        maximum_acquisition_cost_cents=50_000
    )

    assert constraints.violations(
        example_stats
    ) == ("acquisition_cost",)


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, True, float("nan")]
)
def test_invalid_probability_constraint(value):

    with pytest.raises(ValueError):

        SearchConstraints(
            minimum_funding_probability=value
        )


# ==================================================
# Ranking
# ==================================================

def fake_evaluation(
    candidate_id,
    score,
    violations=()
):

    return CandidateEvaluation(
        candidate=ParameterCandidate(
            candidate_id=candidate_id,
            parameters=(("risk", 100),)
        ),

        seed_plan=SeedPlan(42, 10),

        statistics=None,

        cash_interval=normal_mean_interval(
            [100, 200]
        ),

        score=score,

        constraint_violations=violations,

        elapsed_seconds=0
    )


def test_descending_ranking():

    evaluations = (
        fake_evaluation(0, -100),
        fake_evaluation(1, 500),
        fake_evaluation(2, 200)
    )

    ranked = rank_evaluations(evaluations)

    assert [
        evaluation.candidate.candidate_id
        for evaluation in ranked
    ] == [1, 2, 0]


def test_ranking_excludes_ineligible():

    evaluations = (
        fake_evaluation(0, 100),
        fake_evaluation(1, 500, ("cash_ev",)),
        fake_evaluation(2, None)
    )

    ranked = rank_evaluations(evaluations)

    assert len(ranked) == 1

    assert ranked[0].candidate.candidate_id == 0


def test_deterministic_tie_breaking():

    evaluations = (
        fake_evaluation(2, 100),
        fake_evaluation(0, 100),
        fake_evaluation(1, 100)
    )

    ranked = rank_evaluations(evaluations)

    assert [
        evaluation.candidate.candidate_id
        for evaluation in ranked
    ] == [0, 1, 2]


# ==================================================
# Complete search
# ==================================================

def test_staged_candidate_elimination(search):

    result = search.run()

    first, second = result.stages

    assert first.candidate_count == 6

    assert len(first.survivors) == 3

    assert second.candidate_count == 3

    assert len(second.survivors) == 1

    assert result.selected_candidate == (
        second.survivors[0]
    )


def test_total_trial_count(search):

    result = search.run()

    # 6 * 10 + 3 * 20 + 1 * 30

    assert result.total_trials == 150


def test_common_seeds_within_stage(search):

    result = search.run()

    for stage in result.stages:

        plans = {
            evaluation.seed_plan
            for evaluation in stage.evaluations
        }

        assert len(plans) == 1


def test_search_stage_seeds_do_not_overlap(search):

    result = search.run()

    first = result.stages[0].evaluations[0].seed_plan

    second = result.stages[1].evaluations[0].seed_plan

    assert not first.overlaps(second)


def test_independent_confirmation_seeds(search):

    result = search.run()

    confirmation = result.confirmation.seed_plan

    for stage in result.stages:

        for evaluation in stage.evaluations:

            assert not confirmation.overlaps(
                evaluation.seed_plan
            )


def test_confirmation_matches_selected_candidate(search):

    result = search.run()

    assert result.confirmation.candidate == (
        result.selected_candidate
    )


def test_confirmation_uses_bootstrap(search):

    result = search.run()

    assert result.confirmation.cash_interval.method == (
        "bootstrap_percentile_mean"
    )


def test_screening_uses_normal_interval(search):

    result = search.run()

    for stage in result.stages:

        for evaluation in stage.evaluations:

            assert evaluation.cash_interval.method == (
                "normal_mean"
            )


def test_search_is_reproducible(search):

    assert search.run() == search.run()


def test_progress_callback(search):

    updates = []

    result = search.run(
        on_progress=lambda stage, completed, total:
            updates.append((stage, completed, total))
    )

    assert len(updates) == 10

    assert updates[-1] == (
        "confirmation", 1, 1
    )

    assert result.confirmation is not None


# ==================================================
# Economic outcome classification
# ==================================================

def test_no_eligible_candidates(search):

    candidate = replace(
        search,

        config=replace(
            search.config,

            constraints=SearchConstraints(
                minimum_cash_ev_cents=100_000_000
            )
        )
    )

    result = candidate.run()

    assert result.status is (
        ConfirmationStatus.NO_ELIGIBLE_CANDIDATE
    )

    assert result.selected_candidate is None

    assert result.confirmation is None

    assert result.total_trials == 60


def test_negative_ev_confirmation(
    search,
    simulator
):

    losing = replace(
        simulator,

        source=BernoulliOutcomeSource(
            win_probability=0.0,
            reward_risk=Fraction(38, 25),
            trades_per_session=5
        )
    )

    candidate = replace(
        search,
        factory=lambda parameters: losing
    )

    result = candidate.run()

    assert result.status is (
        ConfirmationStatus.NEGATIVE_EV
    )

    assert not result.positive_ev_confirmed

    assert result.confirmation.cash_interval.upper < 0


def test_positive_ev_confirmation(
    search,
    simulator
):

    winning = replace(
        simulator,

        source=ReplayOutcomeSource(
            history=tuple(
                (
                    TradeOpportunity(
                        Fraction(5)
                    ),
                )
                for _ in range(10)
            )
        ),

        config=replace(
            simulator.config,
            maximum_sessions=10,
            commission_cents=0
        )
    )

    candidate = replace(
        search,
        factory=lambda parameters: winning
    )

    result = candidate.run()

    assert result.status is (
        ConfirmationStatus.POSITIVE_EV
    )

    assert result.positive_ev_confirmed

    assert result.confirmation.cash_interval.lower > 0


def test_factory_errors_are_not_suppressed(search):

    def invalid_factory(candidate):

        raise RuntimeError("Invalid simulator")

    candidate = replace(
        search,
        factory=invalid_factory
    )

    with pytest.raises(
        RuntimeError,
        match="Invalid simulator"
    ):

        candidate.run()