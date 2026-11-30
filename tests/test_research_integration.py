import pytest

from dataclasses import replace

from scripts.experiment_sensitivity import (
    build_reference_simulator,
    build_factory
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner,
    ParallelConfig,
    BootstrapConfig,
    ExperimentDatabase,
    ExperimentRecord,
    ExperimentPersistenceError,
    ParameterAxis,
    ParameterSpace,
    ParameterSearch,
    SearchConfig,
    SearchStage,
    MarketAssumptions,
    SensitivityScenario,
    SensitivityRunner,
    build_experiment_record,
    archive_monte_carlo,
    archive_optimization,
    archive_sensitivity,
    summarize_archive,
    format_archive_summary
)

from openquant.research.persistence import (
    snapshot_fingerprint
)

from openquant.simulation.policies import (
    FixedRiskPolicy
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def simulator():

    base = build_reference_simulator()

    return replace(
        base,

        config=replace(
            base.config,
            maximum_sessions=15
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


@pytest.fixture
def experiment(runner):

    return runner.run()


@pytest.fixture
def database(tmp_path):

    return ExperimentDatabase(
        tmp_path / "experiments"
    )


# ==================================================
# Configuration provenance
# ==================================================

def test_configuration_fingerprint(runner):

    expected = snapshot_fingerprint({
        "simulator": runner.simulator,
        "monte_carlo": runner.config
    })

    assert runner.configuration_fingerprint() == expected


def test_result_contains_fingerprint(
    runner,
    experiment
):

    assert experiment.configuration_fingerprint == (
        runner.configuration_fingerprint()
    )


def test_fingerprint_reproducible(runner):

    assert runner.configuration_fingerprint() == (
        runner.configuration_fingerprint()
    )


def test_worker_count_does_not_change_fingerprint(
    runner
):

    parallel = replace(
        runner,

        execution=ParallelConfig(
            workers=4,
            chunk_size=128
        )
    )

    assert parallel.configuration_fingerprint() == (
        runner.configuration_fingerprint()
    )


def test_risk_changes_fingerprint(runner):

    simulator = replace(
        runner.simulator,

        risk_policies=replace(
            runner.simulator.risk_policies,

            evaluation=FixedRiskPolicy(
                10_000
            )
        )
    )

    changed = replace(
        runner,
        simulator=simulator
    )

    assert changed.configuration_fingerprint() != (
        runner.configuration_fingerprint()
    )


def test_seed_changes_fingerprint(runner):

    changed = replace(
        runner,

        config=replace(
            runner.config,
            base_seed=1000
        )
    )

    assert changed.configuration_fingerprint() != (
        runner.configuration_fingerprint()
    )


def test_horizon_changes_fingerprint(runner):

    changed = replace(
        runner,

        simulator=replace(
            runner.simulator,

            config=replace(
                runner.simulator.config,
                maximum_sessions=30
            )
        )
    )

    assert changed.configuration_fingerprint() != (
        runner.configuration_fingerprint()
    )


def test_strict_mode_changes_fingerprint(runner):

    changed = replace(
        runner,

        simulator=replace(
            runner.simulator,

            config=replace(
                runner.simulator.config,

                strict=not runner.simulator.config.strict
            )
        )
    )

    assert changed.configuration_fingerprint() != (
        runner.configuration_fingerprint()
    )


def test_parallel_result_fingerprint(
    runner,
    experiment
):

    parallel = replace(
        runner,

        execution=ParallelConfig(
            workers=2,
            chunk_size=4
        )
    ).run()

    assert parallel.configuration_fingerprint == (
        experiment.configuration_fingerprint
    )

    assert parallel.trials == experiment.trials


# ==================================================
# Archive provenance validation
# ==================================================

def test_archive_configuration_matches_experiment(
    runner,
    experiment
):

    record = archive_monte_carlo(
        "Provenance test",

        runner,

        experiment,

        include_uncertainty=False
    )

    assert record.configuration_fingerprint == (
        experiment.configuration_fingerprint
    )


def test_wrong_runner_rejected(
    runner,
    experiment
):

    wrong = replace(
        runner,

        simulator=replace(
            runner.simulator,

            config=replace(
                runner.simulator.config,

                commission_cents=1000
            )
        )
    )

    # The seed plan and trial count still match.
    # Only the financial configuration differs.

    with pytest.raises(
        ExperimentPersistenceError,
        match="configuration fingerprint"
    ):

        archive_monte_carlo(
            "Incorrect configuration",

            wrong,

            experiment,

            include_uncertainty=False
        )


def test_missing_provenance_rejected(
    runner,
    experiment
):

    changed = replace(
        experiment,
        configuration_fingerprint=None
    )

    with pytest.raises(
        ExperimentPersistenceError,
        match="missing configuration provenance"
    ):

        archive_monte_carlo(
            "Missing provenance",

            runner,

            changed,

            include_uncertainty=False
        )


def test_execution_settings_can_differ(
    runner,
    experiment
):

    changed = replace(
        runner,

        execution=ParallelConfig(
            workers=4
        )
    )

    record = archive_monte_carlo(
        "Compatible execution settings",

        changed,

        experiment,

        include_uncertainty=False
    )

    assert record.configuration_fingerprint == (
        experiment.configuration_fingerprint
    )


# ==================================================
# Experiment types
# ==================================================

def test_generic_experiment_type():

    record = build_experiment_record(
        name="Generic",

        configuration={},

        results={}
    )

    assert record.experiment_type == "generic"


def test_monte_carlo_experiment_type(
    runner,
    experiment
):

    record = archive_monte_carlo(
        "Monte Carlo",

        runner,

        experiment,

        include_uncertainty=False
    )

    assert record.experiment_type == "monte_carlo"


def test_legacy_monte_carlo_archive(
    runner,
    experiment
):

    record = archive_monte_carlo(
        "Legacy",

        runner,

        experiment,

        include_uncertainty=False
    )

    payload = record.payload

    del payload["experiment_type"]

    legacy = ExperimentRecord.create(
        payload
    )

    legacy.verify()

    assert legacy.experiment_type == "monte_carlo"

    assert summarize_archive(
        legacy
    ).trial_count == 20


def test_invalid_experiment_type():

    with pytest.raises(ValueError):

        build_experiment_record(
            name="Invalid",

            configuration={},

            results={},

            experiment_type=""
        )


# ==================================================
# Monte Carlo reporting
# ==================================================

def test_monte_carlo_archive_summary(
    runner,
    experiment
):

    record = archive_monte_carlo(
        "Monte Carlo summary",

        runner,

        experiment,

        include_uncertainty=False
    )

    summary = summarize_archive(record)

    assert summary.trial_count == 20

    assert summary.experiment_type == "monte_carlo"

    assert summary.cash_ev_cents == (
        sum(
            trial.net_cash_cents
            for trial in experiment.trials
        ) / 20
    )


def test_generic_archive_summary():

    record = build_experiment_record(
        name="Generic",
        configuration={},
        results={}
    )

    summary = summarize_archive(record)

    assert summary.trial_count is None

    assert summary.cash_ev_cents is None

    assert "N/A" in format_archive_summary(summary)


# ==================================================
# Optimization archive integration
# ==================================================

@pytest.fixture
def optimization(simulator):

    search = ParameterSearch(
        space=ParameterSpace(
            axes=(
                ParameterAxis(
                    "risk",
                    (10_000, 30_000)
                ),
            )
        ),

        factory=lambda candidate: replace(
            simulator,

            risk_policies=replace(
                simulator.risk_policies,

                evaluation=FixedRiskPolicy(
                    candidate.get("risk")
                )
            )
        ),

        config=SearchConfig(
            stages=(
                SearchStage(
                    "selection",
                    10,
                    1
                ),
            ),

            confirmation_trials=20,

            allow_approximations=True,

            bootstrap=BootstrapConfig(
                resamples=100
            )
        ),

        funded_drawdown_cents=100_000
    )

    return search, search.run()


def test_optimization_archive_summary(
    simulator,
    optimization
):

    search, result = optimization

    record = archive_optimization(
        "Optimization",

        search,

        result,

        base_simulator=simulator,

        factory_description="Test factory"
    )

    summary = summarize_archive(record)

    assert summary.experiment_type == "optimization"

    assert summary.trial_count == result.total_trials

    assert summary.status == result.status.value

    assert summary.cash_ev_cents == (
        result.confirmation.statistics.economics
        .expected_net_cash_cents
    )


# ==================================================
# Sensitivity archive integration
# ==================================================

@pytest.fixture
def sensitivity(simulator):

    assumptions = MarketAssumptions()

    runner = SensitivityRunner(
        reference=SensitivityScenario(
            "Reference",
            assumptions
        ),

        scenarios=(
            SensitivityScenario(
                "Lower win rate",

                replace(
                    assumptions,
                    win_probability=0.39
                )
            ),
        ),

        factory=build_factory(simulator),

        config=MonteCarloConfig(
            trials=20,

            base_seed=42,

            allow_approximations=True
        ),

        funded_drawdown_cents=100_000
    )

    return runner, runner.run()


def test_sensitivity_archive_summary(
    simulator,
    sensitivity
):

    runner, result = sensitivity

    record = archive_sensitivity(
        "Sensitivity",

        runner,

        result,

        base_simulator=simulator,

        factory_description="Test factory"
    )

    summary = summarize_archive(record)

    assert summary.experiment_type == "sensitivity"

    assert summary.trial_count == result.total_trials

    assert summary.cash_ev_cents == (
        result.reference.cash_ev_cents
    )


# ==================================================
# Mixed experiment database
# ==================================================

def test_mixed_archive_database(
    database,
    runner,
    experiment,
    simulator,
    optimization,
    sensitivity
):

    search, optimization_result = optimization

    sensitivity_runner, sensitivity_result = sensitivity

    records = (
        archive_monte_carlo(
            "Monte Carlo",

            runner,

            experiment,

            include_uncertainty=False
        ),

        archive_optimization(
            "Optimization",

            search,

            optimization_result,

            base_simulator=simulator,

            factory_description="Test factory"
        ),

        archive_sensitivity(
            "Sensitivity",

            sensitivity_runner,

            sensitivity_result,

            base_simulator=simulator,

            factory_description="Test factory"
        )
    )

    for record in records:

        database.save(record)

    loaded = database.load_all()

    assert len(loaded) == 3

    assert {
        record.experiment_type
        for record in loaded
    } == {
        "monte_carlo",
        "optimization",
        "sensitivity"
    }

    for record in loaded:

        record.verify()

        summary = summarize_archive(record)

        assert summary.trial_count > 0

        assert format_archive_summary(summary)


def test_archive_read_does_not_require_simulation(
    database
):

    record = build_experiment_record(
        name="Stored experiment",

        configuration={"risk": 300},

        results={"value": 100}
    )

    database.save(record)

    restored = database.get(
        record.experiment_id
    )

    assert restored == record