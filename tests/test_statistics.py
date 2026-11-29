import pytest

from dataclasses import replace
from fractions import Fraction

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from openquant.propfirm.validation import SimulationMode

from openquant.simulation.outcomes import (
    ReplayOutcomeSource,
    TradeOpportunity
)

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies,
    SessionTradingPolicy,
    StageSessionPolicies
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner,
    summarize_experiment,
    summarize_distribution,
    summarize_downside,
    format_research_report
)

from openquant.research.statistics import (
    safe_ratio,
    quantile,
    expected_shortfall
)

from openquant.research.reporting import (
    money,
    percentage,
    number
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
            maximum_sessions=20,
            strict=False
        )
    )


@pytest.fixture
def experiment(simulator):

    return MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=30,
            base_seed=42,
            allow_approximations=True
        )
    ).run()


@pytest.fixture
def stats(experiment):

    return summarize_experiment(
        experiment,
        funded_drawdown_cents=100_000
    )


def replay(*days):

    return ReplayOutcomeSource(
        history=tuple(
            tuple(
                TradeOpportunity(Fraction(value))
                for value in day
            )
            for day in days
        )
    )


def run_candidate(simulator, trials=1):

    return MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=trials,
            base_seed=42,
            allow_approximations=True
        )
    ).run()


# ==================================================
# Mathematical helpers
# ==================================================

def test_safe_ratio():

    assert safe_ratio(10, 2) == 5

    assert safe_ratio(0, 5) == 0

    assert safe_ratio(5, 0) is None

    assert safe_ratio(0, 0) is None


@pytest.mark.parametrize(
    "probability,expected",
    [
        (0.0, 0),
        (0.25, 10),
        (0.50, 20),
        (0.75, 30),
        (1.0, 40)
    ]
)
def test_quantile(probability, expected):

    assert quantile(
        [40, 10, 30, 0, 20],
        probability
    ) == expected


def test_quantile_interpolation():

    assert quantile([0, 100], 0.25) == 25


def test_single_value_quantile():

    assert quantile([42], 0.95) == 42


def test_quantile_does_not_mutate_input():

    data = [30, 10, 20]

    quantile(data, 0.5)

    assert data == [30, 10, 20]


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("nan"), True]
)
def test_invalid_quantile_probability(probability):

    with pytest.raises(ValueError):

        quantile([1, 2, 3], probability)


def test_empty_quantile():

    with pytest.raises(ValueError):

        quantile([], 0.5)


# ==================================================
# Distribution statistics
# ==================================================

def test_distribution_summary():

    stats = summarize_distribution(
        [0, 10, 20, 30, 40]
    )

    assert stats.count == 5

    assert stats.total == 100

    assert stats.mean == 20

    assert stats.median == 20

    assert stats.sample_variance == 250

    assert stats.standard_deviation == pytest.approx(
        250 ** 0.5
    )

    assert stats.standard_error == pytest.approx(
        (250 / 5) ** 0.5
    )

    assert stats.minimum == 0

    assert stats.maximum == 40

    assert stats.p05 == pytest.approx(2)

    assert stats.p95 == pytest.approx(38)

    assert stats.skewness == pytest.approx(0)


def test_positive_skewness():

    stats = summarize_distribution(
        [-100, -100, -100, -100, 1000]
    )

    assert stats.skewness > 0

    assert stats.mean > stats.median


def test_negative_skewness():

    stats = summarize_distribution(
        [-1000, 100, 100, 100, 100]
    )

    assert stats.skewness < 0


def test_constant_distribution():

    stats = summarize_distribution(
        [-100, -100, -100]
    )

    assert stats.mean == -100

    assert stats.sample_variance == 0

    assert stats.standard_deviation == 0

    assert stats.skewness is None


def test_single_value_distribution():

    stats = summarize_distribution([100])

    assert stats.count == 1

    assert stats.mean == 100

    assert stats.sample_variance is None

    assert stats.standard_error is None


def test_generator_distribution():

    stats = summarize_distribution(
        value for value in range(5)
    )

    assert stats.mean == 2


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "100"
    ]
)
def test_invalid_distribution_values(value):

    with pytest.raises(ValueError):

        summarize_distribution([0, value])


def test_empty_distribution():

    with pytest.raises(ValueError):

        summarize_distribution([])


# ==================================================
# Downside risk
# ==================================================

def test_outcome_probabilities():

    stats = summarize_downside(
        [-100, -100, 0, 100, 200]
    )

    assert stats.loss_probability == 0.4

    assert stats.profit_probability == 0.4

    assert stats.break_even_probability == 0.2

    assert stats.mean_loss_cents == 100

    assert stats.mean_profit_cents == 150


def test_all_negative_outcomes():

    stats = summarize_downside(
        [-100, -200, -300]
    )

    assert stats.loss_probability == 1

    assert stats.profit_probability == 0

    assert stats.mean_profit_cents is None


def test_all_positive_outcomes():

    stats = summarize_downside(
        [100, 200, 300]
    )

    assert stats.loss_probability == 0

    assert stats.profit_probability == 1

    assert stats.mean_loss_cents is None


def test_all_break_even():

    stats = summarize_downside([0, 0, 0])

    assert stats.break_even_probability == 1

    assert stats.value_at_risk_95_cents == 0

    assert stats.expected_shortfall_95_cents == 0


def test_expected_shortfall_exact_tail():

    data = [-100, -200, -300, -400]

    assert expected_shortfall(
        data, 0.25
    ) == 400

    assert expected_shortfall(
        data, 0.50
    ) == 350


def test_expected_shortfall_fractional_tail():

    data = [-100, -200, -300, -400]

    assert expected_shortfall(
        data, 0.375
    ) == pytest.approx(
        (400 + 0.5 * 300) / 1.5
    )


def test_expected_shortfall_small_sample():

    assert expected_shortfall(
        [-100, -200],
        0.05
    ) == 200


def test_expected_shortfall_all_gains():

    assert expected_shortfall(
        [100, 200, 300],
        0.05
    ) == -100


def test_expected_shortfall_full_distribution():

    assert expected_shortfall(
        [-100, 200],
        1.0
    ) == -50


@pytest.mark.parametrize(
    "probability",
    [0, -0.1, 1.1, float("nan")]
)
def test_invalid_tail_probability(probability):

    with pytest.raises(ValueError):

        expected_shortfall(
            [-100, 100],
            probability
        )


def test_var_and_expected_shortfall():

    stats = summarize_downside(
        [-100, -200, -300, -400]
    )

    assert stats.value_at_risk_95_cents == pytest.approx(
        385
    )

    assert stats.expected_shortfall_95_cents == 400


# ==================================================
# Simulation measurement integration
# ==================================================

def test_available_opportunities(simulator):

    candidate = replace(
        simulator,

        source=replay(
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

    assert result.opportunities_available == 6

    assert result.opportunities_inspected == 2

    assert result.opportunities_executed == 2

    assert result.session_policy_skips == 4


def test_failed_acquisition_expenses(simulator):

    candidate = replace(
        simulator,

        source=replay([-20])
    )

    result = candidate.run()

    assert not result.lifecycle.reached_funded

    assert result.funded_activated_at is None

    assert result.days_to_funding is None

    assert result.acquisition_expenses_cents == 10_000


def test_direct_funded_acquisition(simulator):

    candidate = replace(
        simulator,

        config=replace(
            simulator.config,
            mode=SimulationMode.FUNDED_ONLY
        ),

        source=replay([])
    )

    result = candidate.run()

    assert result.lifecycle.reached_funded

    assert result.days_to_funding == 0

    assert result.acquisition_expenses_cents == 5000


def test_successful_acquisition(simulator):

    candidate = replace(
        simulator,

        source=replay(
            [5],
            [5],
            [5],
            []
        )
    )

    result = candidate.run()

    # Three $495 net winning days.
    # Total evaluation profit = $1,485.
    # Activation occurs on the fourth session.

    assert result.lifecycle.evaluation_passed

    assert result.lifecycle.reached_funded

    assert result.acquisition_expenses_cents == 15_000

    assert result.days_to_funding == 3


def test_acquisition_excludes_funded_recurring_fees(
    simulator
):

    revision = simulator.revision
    ruleset = revision.firm.ruleset

    funded = replace(
        ruleset.funded,

        fees=replace(
            ruleset.funded.fees,
            recurring=25,
            recurring_interval_days=1
        )
    )

    revision = replace(
        revision,

        firm=replace(
            revision.firm,

            ruleset=replace(
                ruleset,
                funded=funded
            )
        )
    )

    candidate = replace(
        simulator,

        revision=revision,

        source=replay(
            [5],
            [5],
            [5],
            [],
            []
        )
    )

    result = candidate.run()

    assert result.lifecycle.reached_funded

    assert result.acquisition_expenses_cents == 15_000

    assert result.lifecycle.expenses_cents == 17_500


# ==================================================
# Experiment aggregation
# ==================================================

def test_trial_count(stats):

    assert stats.trial_count == 30


def test_cash_conservation(stats):

    economics = stats.economics

    assert economics.total_net_cash_cents == (
        economics.total_cash_received_cents
        - economics.total_expenses_cents
    )


def test_expected_cash_matches_distribution(stats):

    assert stats.economics.expected_net_cash_cents == (
        stats.cash_distribution.mean
    )


def test_aggregate_cash_matches_trials(
    stats,
    experiment
):

    assert stats.economics.total_net_cash_cents == sum(
        trial.net_cash_cents
        for trial in experiment.trials
    )


def test_expense_return_identity(stats):

    economics = stats.economics

    assert economics.return_on_expenses == pytest.approx(
        economics.revenue_to_expense_ratio - 1
    )


def test_probability_conservation(stats):

    downside = stats.downside

    assert (
        downside.loss_probability
        + downside.profit_probability
        + downside.break_even_probability
    ) == pytest.approx(1)


def test_evaluation_probability_conservation(stats):

    evaluation = stats.evaluation

    assert (
        evaluation.pass_probability
        + evaluation.failure_probability
        + evaluation.unfinished_probability
    ) == pytest.approx(1)


def test_evaluation_count_conservation(stats):

    evaluation = stats.evaluation

    assert evaluation.accounts_with_evaluations == (
        evaluation.passed_accounts
        + evaluation.failed_accounts
        + evaluation.unfinished_accounts
    )


def test_lifecycle_status_conservation(stats):

    lifecycle = stats.lifecycle

    assert (
        lifecycle.active_accounts
        + lifecycle.closed_accounts
        + lifecycle.terminated_accounts
        + lifecycle.awaiting_activation_accounts
    ) == stats.trial_count


def test_opportunity_conservation(stats):

    efficiency = stats.efficiency

    assert efficiency.opportunities_inspected == (
        efficiency.opportunities_executed
        + efficiency.authorization_rejections
        + efficiency.risk_policy_skips
    )


def test_utilization_range(stats):

    utilization = stats.efficiency.trade_utilization

    if utilization is not None:

        assert 0 <= utilization <= 1


def test_payout_deadline_probabilities(stats):

    payouts = stats.payouts

    assert (
        0
        <= payouts.first_payout_within_30_days
        <= payouts.first_payout_within_60_days
        <= payouts.first_payout_within_90_days
        <= payouts.payout_probability
        <= 1
    )


def test_funding_cost_ratio(stats):

    funding = stats.funding

    if funding.funded_accounts > 0:

        assert funding.cost_per_funded_account_cents == (
            funding.acquisition_expenses_cents
            / funding.funded_accounts
        )

        assert funding.cost_per_drawdown_dollar == (
            funding.cost_per_funded_account_cents
            / 100_000
        )


def test_cash_per_trade(stats):

    efficiency = stats.efficiency

    if efficiency.total_trades > 0:

        assert efficiency.cash_per_trade_cents == (
            stats.economics.total_net_cash_cents
            / efficiency.total_trades
        )


# ==================================================
# Empty and special outcomes
# ==================================================

def test_no_funded_accounts(simulator):

    candidate = replace(
        simulator,
        source=replay([-20])
    )

    experiment = run_candidate(candidate)

    stats = summarize_experiment(
        experiment,
        funded_drawdown_cents=100_000
    )

    assert stats.funding.funded_accounts == 0

    assert stats.funding.cost_per_funded_account_cents is None

    assert stats.funding.cost_per_drawdown_dollar is None

    assert stats.payouts.payout_probability_given_funding is None


def test_no_payouts(simulator):

    candidate = replace(
        simulator,
        source=replay([])
    )

    stats = summarize_experiment(
        run_candidate(candidate)
    )

    assert stats.payouts.payout_probability == 0

    assert stats.payouts.mean_cash_per_payout_cents is None

    assert stats.payouts.median_days_to_first_payout is None


def test_zero_available_opportunities(simulator):

    candidate = replace(
        simulator,
        source=replay([])
    )

    stats = summarize_experiment(
        run_candidate(candidate)
    )

    assert stats.efficiency.opportunities_available == 0

    assert stats.efficiency.trade_utilization is None

    assert stats.efficiency.cash_per_trade_cents is None

    assert stats.efficiency.cash_per_opportunity_cents is None


def test_funded_only_evaluation_statistics(simulator):

    candidate = replace(
        simulator,

        config=replace(
            simulator.config,
            mode=SimulationMode.FUNDED_ONLY
        ),

        source=replay([])
    )

    stats = summarize_experiment(
        run_candidate(candidate)
    )

    assert stats.evaluation.accounts_with_evaluations == 0

    assert stats.evaluation.pass_probability is None

    assert stats.evaluation.failure_probability is None

    assert stats.funding.activation_probability == 1


def test_empty_experiment(experiment):

    empty = replace(
        experiment,
        trials=()
    )

    with pytest.raises(ValueError):

        summarize_experiment(empty)


@pytest.mark.parametrize(
    "drawdown",
    [0, -1, True, 1000.5]
)
def test_invalid_funded_drawdown(
    experiment,
    drawdown
):

    with pytest.raises(ValueError):

        summarize_experiment(
            experiment,
            funded_drawdown_cents=drawdown
        )


# ==================================================
# Reporting
# ==================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        (10000, "$100.00"),
        (-10000, "-$100.00"),
        (0, "$0.00"),
        (None, "N/A")
    ]
)
def test_money_formatting(value, expected):

    assert money(value) == expected


def test_percentage_formatting():

    assert percentage(0.25) == "25.00%"

    assert percentage(None) == "N/A"


def test_number_formatting():

    assert number(1.23456, 3) == "1.235"

    assert number(None) == "N/A"


def test_report_contains_sections(stats):

    report = format_research_report(stats)

    for section in (
        "ECONOMIC PERFORMANCE",
        "EVALUATION AND FUNDING",
        "PAYOUT PERFORMANCE",
        "CASH DISTRIBUTION AND DOWNSIDE RISK",
        "TRADING AND TIME EFFICIENCY",
        "LIFECYCLE OUTCOMES"
    ):

        assert section in report


def test_report_custom_title(stats):

    report = format_research_report(
        stats,
        title="CUSTOM RESEARCH EXPERIMENT"
    )

    assert report.startswith(
        "CUSTOM RESEARCH EXPERIMENT"
    )


def test_aggregation_is_reproducible(experiment):

    assert (
        summarize_experiment(experiment)
        == summarize_experiment(experiment)
    )


# ==================================================
# Reference regression
# ==================================================

@pytest.mark.slow
def test_reference_statistics():

    simulator = build_simulator(
        build_revision(),
        evaluation_risk=100,
        funded_risk=150
    )

    experiment = MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=1000,
            base_seed=42,
            allow_approximations=True
        )
    ).run()

    stats = summarize_experiment(
        experiment,
        funded_drawdown_cents=100_000
    )

    assert stats.trial_count == 1000

    assert stats.economics.total_net_cash_cents == -1_595_840

    assert stats.economics.total_expenses_cents == 11_120_000

    assert stats.economics.total_payout_revenue_cents == 9_524_160

    assert stats.economics.expected_net_cash_cents == pytest.approx(
        -1595.84
    )

    assert stats.evaluation.passed_accounts == 224

    assert stats.evaluation.pass_probability == 0.224

    assert stats.funding.funded_accounts == 224

    assert stats.funding.cost_per_funded_account_cents == pytest.approx(
        11_120_000 / 224
    )

    assert stats.funding.cost_per_drawdown_dollar == pytest.approx(
        0.4964285714
    )

    assert stats.payouts.accounts_receiving_payouts == 63

    assert stats.payouts.payout_probability == 0.063

    assert stats.payouts.payout_probability_given_funding == pytest.approx(
        63 / 224
    )

    assert stats.efficiency.total_trades == 78_445

    assert stats.efficiency.total_sessions == 16_117

    assert stats.cash_distribution.median == -10_000

    assert stats.cash_distribution.minimum == -15_000

    assert stats.cash_distribution.maximum == 685_200