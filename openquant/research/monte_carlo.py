from dataclasses import dataclass, field
from collections.abc import Iterator, Callable
from time import perf_counter

from dataclasses import field

from .parallel import ParallelConfig, ordered_map

from ..simulation.simulator import (
    AccountSimulator,
    SimulationConfig,
    SimulationResult
)

from ..simulation.capabilities import (
    OutcomeCapabilities,
    CapabilityReport,
    inspect_capabilities,
    require_capabilities
)

from .seeds import SeedPlan

@dataclass(frozen=True)
class MonteCarloConfig:

    trials: int = 1000

    base_seed: int = 42

    allow_approximations: bool = False

    def __post_init__(self):

        SeedPlan(
            base_seed=self.base_seed,

            trial_count=self.trials
        )

        if type(self.allow_approximations) is not bool:

            raise TypeError(
                "allow_approximations must be boolean"
            )

    @property
    def seed_plan(self) -> SeedPlan:

        return SeedPlan(
            base_seed=self.base_seed,

            trial_count=self.trials
        )

@dataclass(frozen=True)
class ExperimentMetadata:

    firm_name: str

    account_name: str

    revision_fingerprint: str

    simulation_config: SimulationConfig

    experiment_config: MonteCarloConfig

    capability_report: CapabilityReport

@dataclass(frozen=True)
class TrialResult:

    trial_index: int

    seed: int

    simulation: SimulationResult

    @property
    def net_cash_cents(self) -> int:

        return self.simulation.net_cash_cents

    @property
    def profitable(self) -> bool:

        return self.simulation.profitable

@dataclass(frozen=True)
class MonteCarloResult:

    metadata: ExperimentMetadata

    trials: tuple[TrialResult, ...]

    elapsed_seconds: float = field(
        compare=False
    )

    configuration_fingerprint: str | None = None

    @property
    def trial_count(self) -> int:

        return len(self.trials)

    @property
    def throughput(self) -> float:

        if self.elapsed_seconds <= 0:

            return 0.0

        return (
            self.trial_count
            / self.elapsed_seconds
        )

    @property
    def simulations(
        self
    ) -> tuple[SimulationResult, ...]:

        return tuple(
            trial.simulation
            for trial in self.trials
        )

class ExperimentConfigurationError(ValueError):

    pass


@dataclass(frozen=True)
class MonteCarloRunner:

    simulator: AccountSimulator

    config: MonteCarloConfig

    execution: ParallelConfig = field(
        default_factory=ParallelConfig,
        compare=False
    )

    def __post_init__(self):
        if not isinstance(self.execution, ParallelConfig):

            raise TypeError(
                "Invalid execution configuration"
            )

    def configuration_fingerprint(self) -> str:

        # Local import avoids a circular dependency
        # between monte_carlo and persistence.

        from .persistence import snapshot_fingerprint

        return snapshot_fingerprint({
            "simulator": self.simulator,
            "monte_carlo": self.config
        })

    def preflight(self) -> ExperimentMetadata:

        simulator = self.simulator

        revision = simulator.revision

        validation = revision.validate_for_simulation(
            simulator.config.mode,

            require_verified=(
                simulator.config.require_verified
            )
        )

        if not validation.is_valid:

            raise ExperimentConfigurationError(
                str(validation)
            )

        report = inspect_capabilities(
            revision,

            simulator.config.mode,

            OutcomeCapabilities()
        )

        require_capabilities(
            report,

            allow_approximations=(
                self.config.allow_approximations
            )
        )

        return ExperimentMetadata(
            firm_name=revision.firm.name,

            account_name=(
                revision.firm.ruleset.account_name
            ),

            revision_fingerprint=revision.fingerprint,

            simulation_config=simulator.config,

            experiment_config=self.config,

            capability_report=report
        )

    def _iter_trials(
        self
    ) -> Iterator[TrialResult]:

        for index, seed in enumerate(
            self.config.seed_plan
        ):

            result = self.simulator.run(
                seed=seed,

                account_id=f"trial_{index:08d}"
            )

            yield TrialResult(
                trial_index=index,

                seed=seed,

                simulation=result
            )

    def iter_trials(self):

        self.preflight()

        indices = range(self.config.trials)

        if not self.execution.enabled:

            for trial_index in indices:

                yield self._run_trial(
                    trial_index
                )

            return

        yield from ordered_map(
            _execute_monte_carlo_trial,

            indices,

            self.execution,

            initializer=_initialize_monte_carlo_worker,

            initargs=(self,)
        )

    def _run_trial(self, trial_index: int):

        seed = self.config.seed_plan.seed_for(
            trial_index
        )

        result = self.simulator.run(
            seed=seed,

            account_id=f"trial_{trial_index:08d}"
        )

        return TrialResult(
            trial_index=trial_index,

            seed=seed,

            simulation=result
        )

    def run(
        self,
        *,
        on_progress: (
            Callable[[int, int], None] | None
        ) = None

    ) -> MonteCarloResult:

        metadata = self.preflight()

        started = perf_counter()

        results = []

        configuration_fingerprint = (
            self.configuration_fingerprint()
        )

        for trial in self._iter_trials():

            results.append(trial)

            if on_progress is not None:

                on_progress(
                    len(results),

                    self.config.trials
                )

        elapsed = perf_counter() - started

        if (
            self.configuration_fingerprint()
            != configuration_fingerprint
        ):

            raise RuntimeError(
                "Experiment configuration changed during execution"
            )

        return MonteCarloResult(
            metadata=metadata,

            trials=tuple(results),

            elapsed_seconds=elapsed,

            configuration_fingerprint=configuration_fingerprint
        )


_worker_runner = None


def _initialize_monte_carlo_worker(runner):

    global _worker_runner

    _worker_runner = runner


def _execute_monte_carlo_trial(trial_index: int):

    if _worker_runner is None:

        raise RuntimeError(
            "Monte Carlo worker has not been initialized"
        )

    return _worker_runner._run_trial(
        trial_index
    )

