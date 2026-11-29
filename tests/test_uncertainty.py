import pytest

from dataclasses import replace
from statistics import mean

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from openquant.propfirm.validation import (
    SimulationMode
)

from openquant.simulation.policies import (
    SessionTradingPolicy,
    StageSessionPolicies
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner,
    BootstrapConfig,
    wilson_interval,
    normal_mean_interval,
    bootstrap_mean_interval,
    compare_paired,
    analyze_upper_tail,
    required_sample_size,
    analyze_uncertainty
)

from openquant.research.uncertainty import (
    align_trials,
    validate_confidence,
    validate_sample
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def runner():

    simulator = build_simulator(
        build_revision(),
        evaluation_risk=100,
        funded_risk=150
    )

    simulator = replace(
        simulator,

        config=replace(
            simulator.config,
            maximum_sessions=20
        )
    )

    return MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=50,
            base_seed=42,
            allow_approximations=True
        )
    )


@pytest.fixture
def experiment(runner):

    return runner.run()


@pytest.fixture
def bootstrap():

    return BootstrapConfig(
        resamples=200,
        seed=42
    )


# ==================================================
# Validation
# ==================================================

@pytest.mark.parametrize(
    "confidence",
    [0, 1, -0.1, 1.1, True, float("nan")]
)
def test_invalid_confidence(confidence):

    with pytest.raises(ValueError):

        validate_confidence(confidence)


@pytest.mark.parametrize(
    "sample",
    [
        [],
        [True],
        ["100"],
        [float("nan")],
        [float("inf")]
    ]
)
def test_invalid_sample(sample):

    with pytest.raises(ValueError):

        validate_sample(sample)


# ==================================================
# Wilson intervals
# ==================================================

def test_wilson_reference():

    interval = wilson_interval(50, 100)

    assert interval.estimate == 0.5

    assert interval.lower == pytest.approx(
        0.4038315,
        abs=1e-6
    )

    assert interval.upper == pytest.approx(
        0.5961685,
        abs=1e-6
    )


def test_wilson_zero_successes():

    interval = wilson_interval(0, 100)

    assert interval.estimate == 0

    assert interval.lower == pytest.approx(0)

    assert interval.upper > 0


def test_wilson_all_successes():

    interval = wilson_interval(100, 100)

    assert interval.estimate == 1

    assert interval.lower < 1

    assert interval.upper == pytest.approx(1)


def test_wilson_single_trial():

    interval = wilson_interval(1, 1)

    assert 0 <= interval.lower < 1

    assert interval.upper == pytest.approx(1)


def test_wilson_sample_precision():

    small = wilson_interval(5, 100)

    large = wilson_interval(500, 10_000)

    assert large.width < small.width


@pytest.mark.parametrize(
    "successes,trials",
    [
        (-1, 100),
        (101, 100),
        (0, 0),
        (0, -1),
        (True, 100),
        (1, True),
        (1.5, 100)
    ]
)
def test_invalid_wilson_counts(successes, trials):

    with pytest.raises(ValueError):

        wilson_interval(successes, trials)


# ==================================================
# Normal confidence intervals
# ==================================================

def test_normal_mean_interval():

    interval = normal_mean_interval(
        [0, 10, 20, 30, 40]
    )

    assert interval.estimate == 20

    assert interval.lower == pytest.approx(
        6.14096,
        abs=1e-4
    )

    assert interval.upper == pytest.approx(
        33.85904,
        abs=1e-4
    )


def test_constant_normal_interval():

    interval = normal_mean_interval(
        [100, 100, 100]
    )

    assert interval.lower == 100

    assert interval.upper == 100

    assert interval.significantly_positive


def test_negative_normal_interval():

    interval = normal_mean_interval(
        [-100, -100, -100]
    )

    assert interval.significantly_negative

    assert interval.excludes_zero


def test_normal_interval_includes_zero():

    interval = normal_mean_interval(
        [-100, 100]
    )

    assert not interval.excludes_zero


def test_normal_single_observation_rejected():

    with pytest.raises(ValueError):

        normal_mean_interval([100])


# ==================================================
# Bootstrap intervals
# ==================================================

def test_bootstrap_reproducibility(bootstrap):

    sample = [-100, -150, -100, 500, 1000]

    first = bootstrap_mean_interval(
        sample,
        bootstrap
    )

    second = bootstrap_mean_interval(
        sample,
        bootstrap
    )

    assert first == second


def test_bootstrap_constant_sample(bootstrap):

    interval = bootstrap_mean_interval(
        [42] * 100,
        bootstrap
    )

    assert interval.estimate == 42

    assert interval.lower == 42

    assert interval.upper == 42


def test_bootstrap_estimate(bootstrap):

    sample = [-100, -150, 500, 1000]

    interval = bootstrap_mean_interval(
        sample,
        bootstrap
    )

    assert interval.estimate == mean(sample)

    assert interval.sample_size == len(sample)


def test_bootstrap_bounds(bootstrap):

    sample = [-100, -150, 500, 1000]

    interval = bootstrap_mean_interval(
        sample,
        bootstrap
    )

    assert min(sample) <= interval.lower

    assert interval.lower <= interval.upper

    assert interval.upper <= max(sample)


def test_bootstrap_preserves_input(bootstrap):

    sample = [-100, 100, 500]

    original = sample.copy()

    bootstrap_mean_interval(sample, bootstrap)

    assert sample == original


def test_bootstrap_single_observation(bootstrap):

    with pytest.raises(ValueError):

        bootstrap_mean_interval(
            [100],
            bootstrap
        )


@pytest.mark.parametrize(
    "count",
    [0, -1, 99, True, 200.5]
)
def test_invalid_bootstrap_resamples(count):

    with pytest.raises(ValueError):

        BootstrapConfig(resamples=count)


# ==================================================
# Sample-size planning
# ==================================================

def test_required_sample_size():

    assert required_sample_size(
        100,
        10
    ) == 385


def test_tighter_precision_requires_more_trials():

    loose = required_sample_size(100, 10)

    tight = required_sample_size(100, 5)

    assert tight > loose


def test_higher_confidence_requires_more_trials():

    low = required_sample_size(
        100, 10, 0.90
    )

    high = required_sample_size(
        100, 10, 0.99
    )

    assert high > low


def test_zero_variance_sample_size():

    assert required_sample_size(0, 10) == 2


@pytest.mark.parametrize(
    "deviation,margin",
    [
        (-1, 10),
        (100, 0),
        (100, -1),
        (float("nan"), 10),
        (100, float("inf"))
    ]
)
def test_invalid_sample_size_parameters(
    deviation,
    margin
):

    with pytest.raises(ValueError):

        required_sample_size(deviation, margin)


# ==================================================
# Trial alignment
# ==================================================

def test_alignment_by_seed(experiment):

    shuffled = replace(
        experiment,

        trials=tuple(
            reversed(experiment.trials)
        )
    )

    pairs = align_trials(
        experiment,
        shuffled
    )

    assert len(pairs) == experiment.trial_count

    assert all(
        first.seed == second.seed
        for first, second in pairs
    )


def test_mismatched_seed_rejected(experiment):

    changed = replace(
        experiment.trials[0],
        seed=999_999
    )

    candidate = replace(
        experiment,

        trials=(
            changed,
            *experiment.trials[1:]
        )
    )

    with pytest.raises(ValueError):

        align_trials(experiment, candidate)


def test_duplicate_seed_rejected(experiment):

    candidate = replace(
        experiment,

        trials=(
            experiment.trials[0],
            *experiment.trials
        )
    )

    with pytest.raises(ValueError):

        align_trials(experiment, candidate)


def test_empty_alignment_rejected(experiment):

    empty = replace(
        experiment,
        trials=()
    )

    with pytest.raises(ValueError):

        align_trials(experiment, empty)


# ==================================================
# Paired comparison
# ==================================================

def test_common_path_acknowledgment(
    experiment,
    bootstrap
):

    with pytest.raises(ValueError):

        compare_paired(
            experiment,
            experiment,
            bootstrap=bootstrap
        )


def test_identical_paired_experiment(
    experiment,
    bootstrap
):

    result = compare_paired(
        experiment,
        experiment,
        common_paths_confirmed=True,
        bootstrap=bootstrap
    )

    assert result.difference_cents == 0

    assert result.identical_probability == 1

    assert result.candidate_better_probability == 0

    assert result.bootstrap_interval.lower == 0

    assert result.bootstrap_interval.upper == 0

    assert not result.statistically_superior

    assert not result.statistically_inferior


def shift_cash(experiment, amount):

    trials = []

    for trial in experiment.trials:

        lifecycle = replace(
            trial.simulation.lifecycle,

            cash_received_cents=(
                trial.simulation.lifecycle.cash_received_cents
                + amount
            ),

            net_cash_cents=(
                trial.net_cash_cents
                + amount
            )
        )

        simulation = replace(
            trial.simulation,
            lifecycle=lifecycle
        )

        trials.append(
            replace(
                trial,
                simulation=simulation
            )
        )

    return replace(
        experiment,
        trials=tuple(trials)
    )


def test_known_paired_improvement(
    experiment,
    bootstrap
):

    candidate = shift_cash(
        experiment,
        500
    )

    result = compare_paired(
        experiment,
        candidate,
        common_paths_confirmed=True,
        bootstrap=bootstrap
    )

    assert result.difference_cents == 500

    assert result.bootstrap_interval.lower == 500

    assert result.bootstrap_interval.upper == 500

    assert result.statistically_superior

    assert result.candidate_better_probability == 1


def test_known_paired_inferiority(
    experiment,
    bootstrap
):

    control = shift_cash(
        experiment,
        500
    )

    result = compare_paired(
        control,
        experiment,
        common_paths_confirmed=True,
        bootstrap=bootstrap
    )

    assert result.difference_cents == -500

    assert result.statistically_inferior

    assert result.control_better_probability == 1


def test_paired_policy_integration(
    runner,
    experiment,
    bootstrap
):

    candidate = replace(
        runner.simulator,

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=1
            )
        )
    )

    candidate_result = replace(
        runner,
        simulator=candidate
    ).run()

    comparison = compare_paired(
        experiment,
        candidate_result,
        common_paths_confirmed=True,
        bootstrap=bootstrap
    )

    expected = (
        mean(
            trial.net_cash_cents
            for trial in candidate_result.trials
        )
        -
        mean(
            trial.net_cash_cents
            for trial in experiment.trials
        )
    )

    assert comparison.difference_cents == pytest.approx(
        expected
    )

    assert (
        comparison.candidate_better_probability
        + comparison.control_better_probability
        + comparison.identical_probability
    ) == pytest.approx(1)


# ==================================================
# Tail contributions
# ==================================================

def test_upper_tail_account_count(experiment):

    tail = analyze_upper_tail(
        experiment,
        0.10
    )

    assert tail.account_count == 5


def test_upper_tail_revenue_share(experiment):

    tail = analyze_upper_tail(
        experiment,
        0.10
    )

    if tail.payout_revenue_share is not None:

        assert 0 <= tail.payout_revenue_share <= 1


def test_full_tail(experiment):

    tail = analyze_upper_tail(
        experiment,
        1.0
    )

    assert tail.account_count == (
        experiment.trial_count
    )

    assert tail.remaining_mean_cash_cents is None

    if tail.payout_revenue_share is not None:

        assert tail.payout_revenue_share == 1


def test_tail_mean_ordering(experiment):

    tail = analyze_upper_tail(
        experiment,
        0.10
    )

    assert (
        tail.tail_mean_cash_cents
        >= tail.remaining_mean_cash_cents
    )


@pytest.mark.parametrize(
    "fraction",
    [0, -0.1, 1.1, True, float("nan")]
)
def test_invalid_tail_fraction(
    experiment,
    fraction
):

    with pytest.raises(ValueError):

        analyze_upper_tail(
            experiment,
            fraction
        )


# ==================================================
# Complete uncertainty analysis
# ==================================================

def test_experiment_uncertainty(
    experiment,
    bootstrap
):

    result = analyze_uncertainty(
        experiment,
        bootstrap
    )

    expected = mean(
        trial.net_cash_cents
        for trial in experiment.trials
    )

    assert result.cash_ev_normal.estimate == expected

    assert result.cash_ev_bootstrap.estimate == expected

    assert result.payout.sample_size == (
        experiment.trial_count
    )


def test_uncertainty_reproducibility(
    experiment,
    bootstrap
):

    assert analyze_uncertainty(
        experiment,
        bootstrap
    ) == analyze_uncertainty(
        experiment,
        bootstrap
    )


def test_funded_only_uncertainty(
    runner,
    bootstrap
):

    simulator = replace(
        runner.simulator,

        config=replace(
            runner.simulator.config,
            mode=SimulationMode.FUNDED_ONLY
        )
    )

    experiment = replace(
        runner,
        simulator=simulator
    ).run()

    result = analyze_uncertainty(
        experiment,
        bootstrap
    )

    assert result.evaluation_pass is None

    assert result.funding.estimate == 1


def test_uncertainty_requires_multiple_trials(
    experiment,
    bootstrap
):

    single = replace(
        experiment,

        trials=experiment.trials[:1]
    )

    with pytest.raises(ValueError):

        analyze_uncertainty(
            single,
            bootstrap
        )