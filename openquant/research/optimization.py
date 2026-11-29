from dataclasses import dataclass, field
from enum import Enum
from collections.abc import Callable
from math import isfinite
from time import perf_counter
from .parallel import ParallelConfig

from ..simulation.simulator import AccountSimulator

from .parameters import (
    ParameterCandidate,
    ParameterSpace
)

from .monte_carlo import (
    MonteCarloConfig,
    MonteCarloRunner
)

from .statistics import (
    ResearchStatistics,
    summarize_experiment
)

from .uncertainty import (
    ConfidenceInterval,
    BootstrapConfig,
    normal_mean_interval,
    bootstrap_mean_interval
)

from .seeds import SeedPlan


class SearchObjective(str, Enum):

    CASH_EV = "cash_ev"

    RETURN_ON_EXPENSES = "return_on_expenses"

    FUNDING_PROBABILITY = "funding_probability"

    CASH_PER_SESSION = "cash_per_session"

    CASH_PER_OPPORTUNITY = "cash_per_opportunity"

    CASH_EV_LOWER_BOUND = "cash_ev_lower_bound"


def objective_score(
    stats: ResearchStatistics,
    objective: SearchObjective,
    interval: ConfidenceInterval
) -> float | None:

    if objective is SearchObjective.CASH_EV:
        return stats.economics.expected_net_cash_cents

    if objective is SearchObjective.RETURN_ON_EXPENSES:
        return stats.economics.return_on_expenses

    if objective is SearchObjective.FUNDING_PROBABILITY:
        return stats.funding.activation_probability

    if objective is SearchObjective.CASH_PER_SESSION:
        return stats.efficiency.cash_per_session_cents

    if objective is SearchObjective.CASH_PER_OPPORTUNITY:
        return stats.efficiency.cash_per_opportunity_cents

    if objective is SearchObjective.CASH_EV_LOWER_BOUND:
        return interval.lower

    raise ValueError(f"Unsupported objective: {objective}")

@dataclass(frozen=True)
class SearchConstraints:

    minimum_funding_probability: float | None = None

    minimum_payout_probability: float | None = None

    maximum_acquisition_cost_cents: int | None = None

    maximum_loss_probability: float | None = None

    minimum_cash_ev_cents: int | None = None

    def __post_init__(self):

        for name in (
            "minimum_funding_probability",
            "minimum_payout_probability",
            "maximum_loss_probability"
        ):

            value = getattr(self, name)

            if value is None:
                continue

            if (
                type(value) not in (int, float)
                or not isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Invalid {name}")

        cost = self.maximum_acquisition_cost_cents

        if cost is not None and (
            type(cost) is not int or cost < 0
        ):
            raise ValueError("Invalid acquisition cost")

        ev = self.minimum_cash_ev_cents

        if ev is not None and type(ev) is not int:
            raise ValueError("Invalid minimum cash EV")

    def violations(
        self,
        stats: ResearchStatistics
    ) -> tuple[str, ...]:

        failures = []

        if (
            self.minimum_funding_probability is not None
            and stats.funding.activation_probability
            < self.minimum_funding_probability
        ):
            failures.append("funding_probability")

        if (
            self.minimum_payout_probability is not None
            and stats.payouts.payout_probability
            < self.minimum_payout_probability
        ):
            failures.append("payout_probability")

        if self.maximum_acquisition_cost_cents is not None:

            cost = stats.funding.cost_per_funded_account_cents

            if (
                cost is None
                or cost > self.maximum_acquisition_cost_cents
            ):
                failures.append("acquisition_cost")

        if (
            self.maximum_loss_probability is not None
            and stats.downside.loss_probability
            > self.maximum_loss_probability
        ):
            failures.append("loss_probability")

        if (
            self.minimum_cash_ev_cents is not None
            and stats.economics.expected_net_cash_cents
            < self.minimum_cash_ev_cents
        ):
            failures.append("cash_ev")

        return tuple(failures)

@dataclass(frozen=True)
class SearchStage:

    name: str

    trials: int

    keep: int

    def __post_init__(self):

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Stage name cannot be empty")

        if type(self.trials) is not int or self.trials < 2:
            raise ValueError("Stage requires at least two trials")

        if type(self.keep) is not int or self.keep <= 0:
            raise ValueError("Keep count must be positive")


@dataclass(frozen=True)
class SearchConfig:

    stages: tuple[SearchStage, ...]

    confirmation_trials: int = 10_000

    base_seed: int = 42

    objective: SearchObjective = SearchObjective.CASH_EV

    constraints: SearchConstraints = SearchConstraints()

    bootstrap: BootstrapConfig = BootstrapConfig()

    allow_approximations: bool = False

    maximum_candidates: int = 10_000

    def __post_init__(self):

        if not isinstance(self.stages, tuple) or not self.stages:
            raise ValueError("At least one search stage is required")

        if any(
            not isinstance(stage, SearchStage)
            for stage in self.stages
        ):
            raise TypeError("Invalid search stage")

        for previous, current in zip(
            self.stages,
            self.stages[1:]
        ):

            if current.trials < previous.trials:
                raise ValueError("Trial counts must not decrease")

            if current.keep > previous.keep:
                raise ValueError("Keep counts must not increase")

        if self.stages[-1].keep != 1:
            raise ValueError(
                "Final search stage must select one candidate"
            )

        if (
            type(self.confirmation_trials) is not int
            or self.confirmation_trials < 2
        ):
            raise ValueError("Invalid confirmation trial count")

        if type(self.base_seed) is not int or self.base_seed < 0:
            raise ValueError("Invalid base seed")

        if not isinstance(self.objective, SearchObjective):
            raise TypeError("Invalid search objective")

        if type(self.allow_approximations) is not bool:
            raise TypeError("Invalid approximation flag")

        if (
            type(self.maximum_candidates) is not int
            or self.maximum_candidates <= 0
        ):
            raise ValueError("Invalid maximum candidate count")

    @property
    def confirmation_seed_plan(self) -> SeedPlan:

        return SeedPlan(
            base_seed=(
                self.base_seed
                + sum(stage.trials for stage in self.stages)
            ),
            trial_count=self.confirmation_trials
        )

@dataclass(frozen=True)
class CandidateEvaluation:

    candidate: ParameterCandidate

    seed_plan: SeedPlan

    statistics: ResearchStatistics

    cash_interval: ConfidenceInterval

    score: float | None

    constraint_violations: tuple[str, ...]

    elapsed_seconds: float = field(compare=False)

    @property
    def eligible(self) -> bool:

        return (
            self.score is not None
            and not self.constraint_violations
        )


@dataclass(frozen=True)
class SearchStageResult:

    stage: SearchStage

    evaluations: tuple[CandidateEvaluation, ...]

    survivors: tuple[ParameterCandidate, ...]

    @property
    def candidate_count(self) -> int:

        return len(self.evaluations)


class ConfirmationStatus(str, Enum):

    NO_ELIGIBLE_CANDIDATE = "no_eligible_candidate"

    CONSTRAINTS_FAILED = "constraints_failed"

    POSITIVE_EV = "positive_ev"

    NEGATIVE_EV = "negative_ev"

    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class SearchResult:

    stages: tuple[SearchStageResult, ...]

    selected_candidate: ParameterCandidate | None

    confirmation: CandidateEvaluation | None

    status: ConfirmationStatus

    elapsed_seconds: float = field(compare=False)

    @property
    def total_trials(self) -> int:

        count = sum(
            evaluation.seed_plan.trial_count

            for stage in self.stages

            for evaluation in stage.evaluations
        )

        if self.confirmation is not None:

            count += self.confirmation.seed_plan.trial_count

        return count

    @property
    def positive_ev_confirmed(self) -> bool:

        return self.status is ConfirmationStatus.POSITIVE_EV

SimulatorFactory = Callable[
    [ParameterCandidate],
    AccountSimulator
]

ProgressCallback = Callable[
    [str, int, int],
    None
]

@dataclass(frozen=True)
class ParameterSearch:

    space: ParameterSpace

    factory: SimulatorFactory

    config: SearchConfig

    funded_drawdown_cents: int | None = None

    execution: ParallelConfig = ParallelConfig()

    def __post_init__(self):

        if self.space.size > self.config.maximum_candidates:

            raise ValueError(
                f"Search contains {self.space.size:,} candidates; "
                f"maximum is {self.config.maximum_candidates:,}"
            )

        if not callable(self.factory):
            raise TypeError("Simulator factory must be callable")

        if self.funded_drawdown_cents is not None and (
            type(self.funded_drawdown_cents) is not int
            or self.funded_drawdown_cents <= 0
        ):
            raise ValueError("Invalid funded drawdown")

    def evaluate(
        self,
        candidate: ParameterCandidate,
        seed_plan: SeedPlan,
        *,
        confirmation: bool = False
    ) -> CandidateEvaluation:

        started = perf_counter()

        simulator = self.factory(candidate)

        runner = MonteCarloRunner(
            simulator=simulator,

            config=MonteCarloConfig(
                trials=seed_plan.trial_count,

                base_seed=seed_plan.base_seed,

                allow_approximations=(
                    self.config.allow_approximations
                )
            ),

            execution=self.execution
        )

        experiment = runner.run()

        stats = summarize_experiment(
            experiment,
            funded_drawdown_cents=self.funded_drawdown_cents
        )

        cash = tuple(
            trial.net_cash_cents
            for trial in experiment.trials
        )

        if confirmation:

            interval = bootstrap_mean_interval(
                cash,
                self.config.bootstrap
            )

        else:

            interval = normal_mean_interval(
                cash,
                self.config.bootstrap.confidence
            )

        score = objective_score(
            stats,
            self.config.objective,
            interval
        )

        return CandidateEvaluation(
            candidate=candidate,

            seed_plan=seed_plan,

            statistics=stats,

            cash_interval=interval,

            score=score,

            constraint_violations=(
                self.config.constraints.violations(stats)
            ),

            elapsed_seconds=perf_counter() - started
        )

    def run(
        self,
        *,
        on_progress: ProgressCallback | None = None
    ) -> SearchResult:

        started = perf_counter()

        candidates = tuple(
            self.space.candidates()
        )

        completed_stages = []

        next_seed = self.config.base_seed

        for stage in self.config.stages:

            seed_plan = SeedPlan(
                base_seed=next_seed,
                trial_count=stage.trials
            )

            next_seed += stage.trials

            evaluations = []

            for index, candidate in enumerate(candidates):

                evaluation = self.evaluate(
                    candidate,
                    seed_plan
                )

                evaluations.append(evaluation)

                if on_progress is not None:

                    on_progress(
                        stage.name,
                        index + 1,
                        len(candidates)
                    )

            ranked = rank_evaluations(
                tuple(evaluations)
            )

            survivors = tuple(
                evaluation.candidate
                for evaluation in ranked[:stage.keep]
            )

            completed_stages.append(
                SearchStageResult(
                    stage=stage,
                    evaluations=tuple(evaluations),
                    survivors=survivors
                )
            )

            if not survivors:

                return SearchResult(
                    stages=tuple(completed_stages),
                    selected_candidate=None,
                    confirmation=None,
                    status=ConfirmationStatus.NO_ELIGIBLE_CANDIDATE,
                    elapsed_seconds=perf_counter() - started
                )

            candidates = survivors

        selected = candidates[0]

        confirmation = self.evaluate(
            selected,
            self.config.confirmation_seed_plan,
            confirmation=True
        )

        if on_progress is not None:

            on_progress("confirmation", 1, 1)

        if not confirmation.eligible:

            status = ConfirmationStatus.CONSTRAINTS_FAILED

        elif confirmation.cash_interval.lower > 0:

            status = ConfirmationStatus.POSITIVE_EV

        elif confirmation.cash_interval.upper < 0:

            status = ConfirmationStatus.NEGATIVE_EV

        else:

            status = ConfirmationStatus.INCONCLUSIVE

        return SearchResult(
            stages=tuple(completed_stages),

            selected_candidate=selected,

            confirmation=confirmation,

            status=status,

            elapsed_seconds=perf_counter() - started
        )

def rank_evaluations(
    evaluations: tuple[CandidateEvaluation, ...]
) -> tuple[CandidateEvaluation, ...]:

    eligible = [
        evaluation
        for evaluation in evaluations
        if evaluation.eligible
    ]

    return tuple(
        sorted(
            eligible,

            key=lambda evaluation: (
                -evaluation.score,
                evaluation.candidate.candidate_id
            )
        )
    )

