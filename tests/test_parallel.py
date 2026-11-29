import pytest
import pickle

from dataclasses import replace

from scripts.experiment_sensitivity import (
    build_reference_simulator
)

from openquant.research import (
    ParallelConfig,
    MonteCarloConfig,
    MonteCarloRunner,
    summarize_experiment,
    ParameterAxis,
    ParameterSpace,
    ParameterSearch,
    SearchConfig,
    SearchStage,
    BootstrapConfig,
    MarketAssumptions,
    SensitivityScenario,
    SensitivityRunner
)

from openquant.research.parallel import (
    ordered_map
)


# ==================================================
# Module-level worker functions
# ==================================================

def square(value):

    return value * value


def failing_worker(value):

    if value == 3:

        raise RuntimeError("Worker failure")

    return value


def worker_initializer():

    global initialized_value

    initialized_value = 10


def initialized_worker(value):

    return value + initialized_value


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

            maximum_sessions=15,

            strict=False
        )
    )


@pytest.fixture
def runner(simulator):

    return MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=40,

            base_seed=42,

            allow_approximations=True
        )
    )


@pytest.fixture
def serial(runner):

    return runner.run()


# ==================================================
# Parallel configuration
# ==================================================

def test_default_execution():

    config = ParallelConfig()

    assert config.workers == 1

    assert config.chunk_size == 64

    assert not config.enabled


def test_parallel_enabled():

    assert ParallelConfig(
        workers=2
    ).enabled


@pytest.mark.parametrize(
    "workers",
    [0, -1, True, 1.5, "4"]
)
def test_invalid_workers(workers):

    with pytest.raises(ValueError):

        ParallelConfig(
            workers=workers
        )


@pytest.mark.parametrize(
    "chunk",
    [0, -1, True, 1.5, "64"]
)
def test_invalid_chunk_size(chunk):

    with pytest.raises(ValueError):

        ParallelConfig(
            chunk_size=chunk
        )


def test_automatic_workers():

    config = ParallelConfig.automatic()

    assert config.workers >= 1


def test_automatic_reserved_cores():

    config = ParallelConfig.automatic(
        reserve_cores=100_000
    )

    assert config.workers == 1


def test_invalid_reserved_cores():

    with pytest.raises(ValueError):

        ParallelConfig.automatic(
            reserve_cores=-1
        )


# ==================================================
# Ordered execution
# ==================================================

def test_serial_ordered_map():

    result = tuple(
        ordered_map(
            square,
            range(10)
        )
    )

    assert result == tuple(
        value ** 2
        for value in range(10)
    )


def test_parallel_ordered_map():

    result = tuple(
        ordered_map(
            square,

            range(100),

            ParallelConfig(
                workers=2,
                chunk_size=7
            )
        )
    )

    assert result == tuple(
        value ** 2
        for value in range(100)
    )


def test_empty_parallel_map():

    result = tuple(
        ordered_map(
            square,

            (),

            ParallelConfig(
                workers=2
            )
        )
    )

    assert result == ()


def test_worker_initializer():

    result = tuple(
        ordered_map(
            initialized_worker,

            range(10),

            ParallelConfig(
                workers=2,
                chunk_size=2
            ),

            initializer=worker_initializer
        )
    )

    assert result == tuple(
        value + 10
        for value in range(10)
    )


def test_serial_exception_propagation():

    with pytest.raises(
        RuntimeError,
        match="Worker failure"
    ):

        tuple(
            ordered_map(
                failing_worker,
                range(10)
            )
        )


def test_parallel_exception_propagation():

    with pytest.raises(
        RuntimeError,
        match="Worker failure"
    ):

        tuple(
            ordered_map(
                failing_worker,

                range(10),

                ParallelConfig(
                    workers=2,
                    chunk_size=2
                )
            )
        )


# ==================================================
# Serialization compatibility
# ==================================================

def test_simulator_pickling(simulator):

    restored = pickle.loads(
        pickle.dumps(simulator)
    )

    assert restored == simulator


def test_runner_pickling(runner):

    restored = pickle.loads(
        pickle.dumps(runner)
    )

    assert restored == runner


def test_trial_pickling(serial):

    trial = serial.trials[0]

    restored = pickle.loads(
        pickle.dumps(trial)
    )

    assert restored == trial


# ==================================================
# Monte Carlo equivalence
# ==================================================

def test_serial_parallel_equivalence(
    runner,
    serial
):

    parallel = replace(
        runner,

        execution=ParallelConfig(
            workers=2,
            chunk_size=8
        )
    ).run()

    assert parallel.trials == serial.trials

    assert parallel.trial_count == serial.trial_count


def test_parallel_seed_order(
    runner
):

    result = replace(
        runner,

        execution=ParallelConfig(
            workers=2,
            chunk_size=3
        )
    ).run()

    assert [
        trial.seed
        for trial in result.trials
    ] == list(range(42, 82))


def test_parallel_trial_indices(
    runner
):

    result = replace(
        runner,

        execution=ParallelConfig(
            workers=2,
            chunk_size=7
        )
    ).run()

    assert [
        trial.trial_index
        for trial in result.trials
    ] == list(range(40))


def test_parallel_account_identifiers(
    runner,
    serial
):

    parallel = replace(
        runner,

        execution=ParallelConfig(
            workers=2
        )
    ).run()

    serial_ids = [
        trial.simulation.lifecycle.account_id
        for trial in serial.trials
    ]

    parallel_ids = [
        trial.simulation.lifecycle.account_id
        for trial in parallel.trials
    ]

    assert parallel_ids == serial_ids

    assert len(set(parallel_ids)) == 40


@pytest.mark.parametrize(
    "chunk",
    [1, 7, 128]
)
def test_chunk_size_invariance(
    runner,
    serial,
    chunk
):

    result = replace(
        runner,

        execution=ParallelConfig(
            workers=2,
            chunk_size=chunk
        )
    ).run()

    assert result.trials == serial.trials


def test_worker_count_invariance(
    runner,
    serial
):

    result = replace(
        runner,

        execution=ParallelConfig(
            workers=3,
            chunk_size=4
        )
    ).run()

    assert result.trials == serial.trials


def test_workers_exceed_trials(runner):

    small = replace(
        runner,

        config=replace(
            runner.config,
            trials=2
        )
    )

    serial = small.run()

    parallel = replace(
        small,

        execution=ParallelConfig(
            workers=4,
            chunk_size=1
        )
    ).run()

    assert parallel.trials == serial.trials


def test_parallel_reproducibility(runner):

    candidate = replace(
        runner,

        execution=ParallelConfig(
            workers=2,
            chunk_size=8
        )
    )

    first = candidate.run()

    second = candidate.run()

    assert first.trials == second.trials


def test_parallel_streaming(runner):

    parallel = replace(
        runner,

        execution=ParallelConfig(
            workers=2
        )
    )

    streamed = tuple(
        parallel.iter_trials()
    )

    retained = parallel.run()

    assert streamed == retained.trials


def test_parallel_progress_callback(runner):

    updates = []

    parallel = replace(
        runner,

        execution=ParallelConfig(
            workers=2,
            chunk_size=5
        )
    )

    parallel.run(
        on_progress=lambda completed, total:
            updates.append(
                (completed, total)
            )
    )

    assert updates == [
        (index, 40)
        for index in range(1, 41)
    ]


def test_parallel_statistics_equivalence(
    runner,
    serial
):

    parallel = replace(
        runner,

        execution=ParallelConfig(
            workers=2
        )
    ).run()

    assert summarize_experiment(
        serial,
        funded_drawdown_cents=100_000
    ) == summarize_experiment(
        parallel,
        funded_drawdown_cents=100_000
    )


# ==================================================
# Strict mode
# ==================================================

def test_strict_parallel_equivalence(runner):

    strict = replace(
        runner,

        simulator=replace(
            runner.simulator,

            config=replace(
                runner.simulator.config,
                strict=True
            )
        )
    )

    serial = strict.run()

    parallel = replace(
        strict,

        execution=ParallelConfig(
            workers=2
        )
    ).run()

    assert serial.trials == parallel.trials


def test_strict_fast_parallel_equivalence(
    runner
):

    fast = replace(
        runner,

        execution=ParallelConfig(
            workers=2
        )
    )

    strict = replace(
        fast,

        simulator=replace(
            fast.simulator,

            config=replace(
                fast.simulator.config,
                strict=True
            )
        )
    )

    assert fast.run().trials == (
        strict.run().trials
    )


# ==================================================
# Parameter search integration
# ==================================================

def test_parallel_search_equivalence(simulator):

    space = ParameterSpace(
        axes=(
            ParameterAxis(
                "control",
                (1, 2)
            ),
        )
    )

    # The factory intentionally returns the same
    # simulator for both candidates.
    #
    # This isolates execution determinism.

    def factory(candidate):

        return simulator

    search = ParameterSearch(
        space=space,

        factory=factory,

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
                resamples=100,
                seed=42
            )
        ),

        funded_drawdown_cents=100_000
    )

    serial = search.run()

    parallel = replace(
        search,

        execution=ParallelConfig(
            workers=2,
            chunk_size=4
        )
    ).run()

    assert serial == parallel


# ==================================================
# Sensitivity integration
# ==================================================

def test_parallel_sensitivity_equivalence(
    simulator
):

    from scripts.experiment_sensitivity import (
        build_factory
    )

    assumptions = MarketAssumptions()

    runner = SensitivityRunner(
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
        ),

        factory=build_factory(simulator),

        config=MonteCarloConfig(
            trials=20,

            base_seed=42,

            allow_approximations=True
        ),

        funded_drawdown_cents=100_000
    )

    serial = runner.run()

    parallel = replace(
        runner,

        execution=ParallelConfig(
            workers=2,
            chunk_size=4
        )
    ).run()

    assert serial == parallel


# ==================================================
# Complete financial regression
# ==================================================

@pytest.mark.slow
def test_parallel_reference_regression():

    runner = MonteCarloRunner(
        simulator=build_reference_simulator(),

        config=MonteCarloConfig(
            trials=10_000,

            base_seed=1_007_250,

            allow_approximations=True
        ),

        execution=ParallelConfig(
            workers=4,

            chunk_size=128
        )
    )

    experiment = runner.run()

    assert experiment.trial_count == 10_000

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