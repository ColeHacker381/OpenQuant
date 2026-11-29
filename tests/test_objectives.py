import pytest

from dataclasses import replace
from fractions import Fraction

from scripts.experiment_lifecycle import (
    build_revision
)

from openquant.propfirm.ruleset import (
    ConsistencyRules
)

from openquant.research.objectives import (
    ceil_fraction,
    consistency_minimum_days,
    build_equal_day_objectives,
    ProfitObjective,
    FundedObjectiveRequest,
    generate_evaluation_objectives,
    generate_funded_objectives,
    generate_risk_reward_candidates,
    required_funded_profit,
    build_objective_risk_axis
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def evaluation():

    rules = build_revision().firm.ruleset.evaluation

    return replace(
        rules,
        profit_target=1250,
        minimum_trading_days=3,
        maximum_trading_days=None,
        maximum_calendar_days=None,
        consistency=ConsistencyRules(
            maximum_ratio=0.40
        )
    )


@pytest.fixture
def funded():

    rules = build_revision().firm.ruleset.funded

    return replace(
        rules,

        consistency=None,

        payout=replace(
            rules.payout,

            minimum_amount=250,

            maximum_amount=None,

            maximum_total_payouts=None,

            minimum_profitable_days=5,

            minimum_trading_days=0,

            profitable_day_threshold=100,

            minimum_balance_after_payout=None,

            maximum_withdrawal_ratio=None,

            consistency=None
        )
    )


@pytest.fixture
def objective():

    return build_equal_day_objectives(
        required_profit_cents=125_000,
        minimum_days=3,
        maximum_days=3
    )[0]


# ==================================================
# Exact mathematical helpers
# ==================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        (Fraction(1), 1),
        (Fraction(3, 2), 2),
        (Fraction(125_000, 3), 41_667),
        (Fraction(-3, 2), -1),
        (Fraction(0), 0)
    ]
)
def test_ceil_fraction(value, expected):

    assert ceil_fraction(value) == expected


@pytest.mark.parametrize(
    "ratio,days",
    [
        (1.0, 1),
        (0.5, 2),
        (0.4, 3),
        (0.25, 4),
        (0.20, 5),
        (0.33, 4)
    ]
)
def test_consistency_minimum_days(ratio, days):

    assert consistency_minimum_days(
        ConsistencyRules(
            maximum_ratio=ratio
        )
    ) == days


def test_no_consistency():

    assert consistency_minimum_days(None) == 1


# ==================================================
# Equal-day objectives
# ==================================================

def test_equal_day_objective(objective):

    assert objective.planned_winning_days == 3

    assert objective.daily_net_target_cents == 41_667

    assert objective.projected_net_profit_cents == 125_001

    assert objective.excess_profit_cents == 1

    assert objective.projected_consistency == Fraction(1, 3)


def test_exact_division():

    result = build_equal_day_objectives(
        required_profit_cents=100_000,
        minimum_days=5,
        maximum_days=5
    )[0]

    assert result.daily_net_target_cents == 20_000

    assert result.excess_profit_cents == 0


def test_minimum_daily_profit():

    result = build_equal_day_objectives(
        required_profit_cents=100_000,
        minimum_days=5,
        maximum_days=5,
        minimum_daily_profit_cents=25_000
    )[0]

    assert result.daily_net_target_cents == 25_000

    assert result.projected_net_profit_cents == 125_000


def test_multiple_objectives():

    results = build_equal_day_objectives(
        required_profit_cents=125_000,
        minimum_days=3,
        maximum_days=8
    )

    assert len(results) == 6

    assert [
        result.planned_winning_days
        for result in results
    ] == list(range(3, 9))


def test_empty_day_range():

    assert build_equal_day_objectives(
        required_profit_cents=125_000,
        minimum_days=5,
        maximum_days=3
    ) == ()


@pytest.mark.parametrize(
    "profit",
    [0, -1, True, 100.5]
)
def test_invalid_required_profit(profit):

    with pytest.raises(ValueError):

        build_equal_day_objectives(
            required_profit_cents=profit,
            minimum_days=3,
            maximum_days=5
        )


# ==================================================
# Evaluation objectives
# ==================================================

def test_reference_evaluation_objectives(evaluation):

    results = generate_evaluation_objectives(
        evaluation,
        maximum_planned_days=6
    )

    assert [
        result.daily_net_target_cents
        for result in results
    ] == [
        41_667,
        31_250,
        25_000,
        20_834
    ]


def test_minimum_trading_days(evaluation):

    rules = replace(
        evaluation,
        minimum_trading_days=5
    )

    results = generate_evaluation_objectives(
        rules,
        maximum_planned_days=8
    )

    assert results[0].planned_winning_days == 5


def test_consistency_overrides_minimum_days(evaluation):

    rules = replace(
        evaluation,

        minimum_trading_days=1,

        consistency=ConsistencyRules(
            maximum_ratio=0.20
        )
    )

    results = generate_evaluation_objectives(
        rules,
        maximum_planned_days=8
    )

    assert results[0].planned_winning_days == 5


def test_maximum_trading_days(evaluation):

    rules = replace(
        evaluation,
        maximum_trading_days=4
    )

    results = generate_evaluation_objectives(
        rules,
        maximum_planned_days=10
    )

    assert len(results) == 2

    assert results[-1].planned_winning_days == 4


def test_maximum_calendar_days(evaluation):

    rules = replace(
        evaluation,
        maximum_calendar_days=4
    )

    results = generate_evaluation_objectives(
        rules,
        maximum_planned_days=10
    )

    assert results[-1].planned_winning_days == 4


def test_insufficient_planning_horizon(evaluation):

    assert generate_evaluation_objectives(
        evaluation,
        maximum_planned_days=2
    ) == ()


# ==================================================
# Funded objective requests
# ==================================================

@pytest.mark.parametrize(
    "amount",
    [0, -1, True, 100.5]
)
def test_invalid_funded_request(amount):

    with pytest.raises(ValueError):

        FundedObjectiveRequest(
            desired_gross_payout_cents=amount
        )


def test_negative_reserve():

    with pytest.raises(ValueError):

        FundedObjectiveRequest(
            desired_gross_payout_cents=100_000,
            reserve_above_start_cents=-1
        )


def test_required_funded_profit(funded):

    request = FundedObjectiveRequest(
        desired_gross_payout_cents=100_000,
        reserve_above_start_cents=100_000
    )

    assert required_funded_profit(
        funded,
        2_500_000,
        request
    ) == 200_000


def test_minimum_payout(funded):

    request = FundedObjectiveRequest(
        desired_gross_payout_cents=10_000
    )

    with pytest.raises(
        ValueError,
        match="below minimum"
    ):

        required_funded_profit(
            funded,
            2_500_000,
            request
        )


def test_maximum_payout(funded):

    funded = replace(
        funded,

        payout=replace(
            funded.payout,
            maximum_amount=500
        )
    )

    request = FundedObjectiveRequest(
        desired_gross_payout_cents=100_000
    )

    with pytest.raises(
        ValueError,
        match="exceeds payout cap"
    ):

        required_funded_profit(
            funded,
            2_500_000,
            request
        )


def test_maximum_total_payout(funded):

    funded = replace(
        funded,

        payout=replace(
            funded.payout,
            maximum_total_payouts=750
        )
    )

    request = FundedObjectiveRequest(
        desired_gross_payout_cents=100_000
    )

    with pytest.raises(ValueError):

        required_funded_profit(
            funded,
            2_500_000,
            request
        )


def test_minimum_remaining_balance(funded):

    funded = replace(
        funded,

        payout=replace(
            funded.payout,
            minimum_balance_after_payout=26_500
        )
    )

    request = FundedObjectiveRequest(
        desired_gross_payout_cents=100_000
    )

    assert required_funded_profit(
        funded,
        2_500_000,
        request
    ) == 250_000


def test_withdrawal_ratio(funded):

    funded = replace(
        funded,

        payout=replace(
            funded.payout,
            maximum_withdrawal_ratio=0.40
        )
    )

    request = FundedObjectiveRequest(
        desired_gross_payout_cents=100_000,
        reserve_above_start_cents=100_000
    )

    assert required_funded_profit(
        funded,
        2_500_000,
        request
    ) == 250_000


def test_funded_objective_generation(funded):

    request = FundedObjectiveRequest(
        desired_gross_payout_cents=100_000,
        reserve_above_start_cents=100_000,
        maximum_planned_days=7
    )

    results = generate_funded_objectives(
        funded,

        starting_balance_cents=2_500_000,

        request=request
    )

    assert len(results) == 3

    assert results[0].planned_winning_days == 5

    assert results[0].daily_net_target_cents == 40_000


def test_funded_profitable_day_threshold(funded):

    funded = replace(
        funded,

        payout=replace(
            funded.payout,
            profitable_day_threshold=500
        )
    )

    request = FundedObjectiveRequest(
        desired_gross_payout_cents=100_000,
        maximum_planned_days=5
    )

    results = generate_funded_objectives(
        funded,

        starting_balance_cents=2_500_000,

        request=request
    )

    assert results[0].daily_net_target_cents == 50_000


def test_funded_consistency(funded):

    funded = replace(
        funded,

        payout=replace(
            funded.payout,

            consistency=ConsistencyRules(
                maximum_ratio=0.10
            )
        )
    )

    results = generate_funded_objectives(
        funded,

        starting_balance_cents=2_500_000,

        request=FundedObjectiveRequest(
            desired_gross_payout_cents=100_000,
            maximum_planned_days=12
        )
    )

    assert results[0].planned_winning_days == 10


# ==================================================
# Risk/reward candidate generation
# ==================================================

def test_exact_risk_candidate(objective):

    candidates = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(38, 25),

        drawdown_cents=100_000,

        commission_cents=500,

        multipliers=(Fraction(1),)
    )

    result = candidates[0]

    assert result.risk_cents == 27_742

    assert result.net_reward_cents >= 41_667

    assert result.reaches_daily_target

    assert not result.breaches_initial_drawdown


def test_minimum_risk_rounding(objective):

    result = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(38, 25),

        drawdown_cents=100_000,

        commission_cents=500,

        multipliers=(Fraction(1),)
    )[0]

    previous_risk = result.risk_cents - 1

    assert (
        int(previous_risk * Fraction(38, 25))
        - 500
    ) < objective.daily_net_target_cents


def test_commission_increases_required_risk(objective):

    free = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(3, 2),

        drawdown_cents=100_000,

        commission_cents=0
    )

    paid = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(3, 2),

        drawdown_cents=100_000,

        commission_cents=500
    )

    assert paid[1].risk_cents > free[1].risk_cents


def test_risk_candidate_ordering(objective):

    candidates = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(3, 2),

        drawdown_cents=100_000
    )

    assert len(candidates) == 3

    assert [
        item.risk_cents
        for item in candidates
    ] == sorted(
        item.risk_cents
        for item in candidates
    )


def test_duplicate_multipliers(objective):

    candidates = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(3, 2),

        drawdown_cents=100_000,

        multipliers=(
            Fraction(1),
            Fraction(1)
        )
    )

    assert len(candidates) == 1


def test_drawdown_breach_boundary():

    objective = build_equal_day_objectives(
        required_profit_cents=100_000,

        minimum_days=1,

        maximum_days=1
    )[0]

    result = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(1),

        drawdown_cents=100_000,

        multipliers=(Fraction(1),)
    )[0]

    assert result.net_loss_cents == 100_000

    assert result.breaches_initial_drawdown


def test_strict_drawdown_boundary():

    objective = build_equal_day_objectives(
        required_profit_cents=100_000,
        minimum_days=1,
        maximum_days=1
    )[0]

    result = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(1),

        drawdown_cents=100_000,

        drawdown_breach_on_equal=False,

        multipliers=(Fraction(1),)
    )[0]

    assert not result.breaches_initial_drawdown


def test_daily_loss_diagnostic(objective):

    result = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(1),

        drawdown_cents=100_000,

        daily_loss_cents=30_000,

        commission_cents=500,

        multipliers=(Fraction(1),)
    )[0]

    assert result.breaches_initial_daily_loss

    assert not result.breaches_initial_drawdown


def test_no_daily_loss_rule(objective):

    result = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(1),

        drawdown_cents=100_000,

        multipliers=(Fraction(1),)
    )[0]

    assert result.breaches_initial_daily_loss is None


def test_below_target_candidate(objective):

    result = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(3, 2),

        drawdown_cents=100_000,

        multipliers=(Fraction(1, 2),)
    )[0]

    assert not result.reaches_daily_target


@pytest.mark.parametrize(
    "ratio",
    [Fraction(0), Fraction(-1), 1.5]
)
def test_invalid_reward_risk(objective, ratio):

    with pytest.raises(ValueError):

        generate_risk_reward_candidates(
            objective,

            reward_risk=ratio,

            drawdown_cents=100_000
        )


# ==================================================
# Parameter search integration
# ==================================================

def test_risk_axis(objective):

    candidates = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(38, 25),

        drawdown_cents=100_000
    )

    axis = build_objective_risk_axis(
        "evaluation_risk_cents",

        candidates,

        extra_risks_cents=(30_000,)
    )

    assert 30_000 in axis.values

    assert axis.values == tuple(
        sorted(set(axis.values))
    )


def test_risk_axis_deduplication(objective):

    candidates = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(3, 2),

        drawdown_cents=100_000
    )

    axis = build_objective_risk_axis(
        "risk",

        candidates + candidates
    )

    assert len(axis.values) == len(candidates)


def test_risk_axis_excludes_breaches(objective):

    candidates = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(1, 10),

        drawdown_cents=100_000
    )

    with pytest.raises(
        ValueError,
        match="No candidate"
    ):

        build_objective_risk_axis(
            "risk",
            candidates
        )


def test_risk_axis_reproducibility(objective):

    candidates = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(38, 25),

        drawdown_cents=100_000
    )

    assert build_objective_risk_axis(
        "risk",
        candidates
    ) == build_objective_risk_axis(
        "risk",
        candidates
    )


def test_reference_candidate_preserved(objective):

    candidates = generate_risk_reward_candidates(
        objective,

        reward_risk=Fraction(38, 25),

        drawdown_cents=100_000
    )

    axis = build_objective_risk_axis(
        "risk",
        candidates,
        extra_risks_cents=(10_000, 30_000)
    )

    assert 10_000 in axis.values

    assert 30_000 in axis.values