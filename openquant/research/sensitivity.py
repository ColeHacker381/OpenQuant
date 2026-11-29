from dataclasses import dataclass, field
from fractions import Fraction
from collections.abc import Callable
from math import isfinite
from time import perf_counter
from .parallel import ParallelConfig

from ..simulation.simulator import AccountSimulator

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
    normal_mean_interval
)

from .seeds import SeedPlan


@dataclass(frozen=True)
class MarketAssumptions:

    win_probability: float = 0.41

    reward_risk: Fraction = Fraction(38, 25)

    commission_cents: int = 500

    opportunities_per_session: int = 5

    evaluation_fee_cents: int = 10_000

    def __post_init__(self):

        p = self.win_probability

        if (
            type(p) not in (int, float)
            or not isfinite(p)
            or not 0 <= p <= 1
        ):
            raise ValueError("Invalid win probability")

        if (
            not isinstance(self.reward_risk, Fraction)
            or self.reward_risk <= 0
        ):
            raise ValueError("Invalid reward/risk")

        for name in (
            "commission_cents",
            "evaluation_fee_cents"
        ):

            value = getattr(self, name)

            if type(value) is not int or value < 0:

                raise ValueError(
                    f"Invalid {name}"
                )

        if (
            type(self.opportunities_per_session) is not int
            or self.opportunities_per_session <= 0
        ):
            raise ValueError("Invalid opportunity count")


@dataclass(frozen=True)
class SensitivityScenario:

    name: str

    assumptions: MarketAssumptions

    def __post_init__(self):

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Scenario name cannot be empty")

        if not isinstance(self.assumptions, MarketAssumptions):
            raise TypeError("Invalid scenario assumptions")

def gross_expectancy_r(
    assumptions: MarketAssumptions
) -> float:

    probability = assumptions.win_probability

    return (
        probability * float(assumptions.reward_risk)
        - (1 - probability)
    )


def net_trade_expectancy_cents(
    assumptions: MarketAssumptions,
    risk_cents: int
) -> float:

    if type(risk_cents) is not int or risk_cents <= 0:
        raise ValueError("Risk must be positive")

    gross_reward = int(
        risk_cents * assumptions.reward_risk
    )

    probability = assumptions.win_probability

    return (
        probability * gross_reward
        - (1 - probability) * risk_cents
        - assumptions.commission_cents
    )


def break_even_win_probability(
    assumptions: MarketAssumptions,
    risk_cents: int
) -> float:

    if type(risk_cents) is not int or risk_cents <= 0:
        raise ValueError("Risk must be positive")

    gross_reward = int(
        risk_cents * assumptions.reward_risk
    )

    return (
        risk_cents + assumptions.commission_cents
    ) / (
        risk_cents + gross_reward
    )

@dataclass(frozen=True)
class ScenarioResult:

    scenario: SensitivityScenario

    seed_plan: SeedPlan

    statistics: ResearchStatistics

    cash_interval: ConfidenceInterval

    elapsed_seconds: float = field(compare=False)

    @property
    def cash_ev_cents(self) -> float:

        return (
            self.statistics.economics
            .expected_net_cash_cents
        )

    @property
    def classification(self) -> str:

        if self.cash_interval.lower > 0:
            return "positive_ev"

        if self.cash_interval.upper < 0:
            return "negative_ev"

        return "inconclusive"


@dataclass(frozen=True)
class SensitivityResult:

    reference: ScenarioResult

    scenarios: tuple[ScenarioResult, ...]

    elapsed_seconds: float = field(compare=False)

    @property
    def total_trials(self) -> int:

        return (
            self.reference.seed_plan.trial_count

            + sum(
                scenario.seed_plan.trial_count
                for scenario in self.scenarios
            )
        )

    @property
    def positive_scenarios(self) -> tuple[ScenarioResult, ...]:

        return tuple(
            scenario
            for scenario in self.scenarios
            if scenario.classification == "positive_ev"
        )

    @property
    def worst_scenario(self) -> ScenarioResult | None:

        return min(
            self.scenarios,
            key=lambda scenario: scenario.cash_ev_cents,
            default=None
        )

    def delta_from_reference_cents(
        self,
        scenario: ScenarioResult
    ) -> float:

        return (
            scenario.cash_ev_cents
            - self.reference.cash_ev_cents
        )

ScenarioFactory = Callable[
    [MarketAssumptions],
    AccountSimulator
]

SensitivityProgress = Callable[
    [str, int, int],
    None
]


@dataclass(frozen=True)
class SensitivityRunner:

    reference: SensitivityScenario

    scenarios: tuple[SensitivityScenario, ...]

    factory: ScenarioFactory

    config: MonteCarloConfig

    funded_drawdown_cents: int | None = None

    confidence: float = 0.95

    execution: ParallelConfig = ParallelConfig()

    def __post_init__(self):

        if not isinstance(self.reference, SensitivityScenario):
            raise TypeError("Invalid reference scenario")

        if not isinstance(self.scenarios, tuple):
            raise TypeError("Scenarios must be a tuple")

        if not self.scenarios:
            raise ValueError("At least one scenario is required")

        if any(
            not isinstance(item, SensitivityScenario)
            for item in self.scenarios
        ):
            raise TypeError("Invalid scenario")

        names = [
            self.reference.name,
            *(item.name for item in self.scenarios)
        ]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate scenario names")

        if not callable(self.factory):
            raise TypeError("Factory must be callable")

        if self.config.trials < 2:
            raise ValueError("At least two trials are required")

        if (
            type(self.confidence) not in (int, float)
            or not isfinite(self.confidence)
            or not 0 < self.confidence < 1
        ):
            raise ValueError("Invalid confidence")

        drawdown = self.funded_drawdown_cents

        if drawdown is not None and (
            type(drawdown) is not int or drawdown <= 0
        ):
            raise ValueError("Invalid funded drawdown")

    def evaluate(
        self,
        scenario: SensitivityScenario
    ) -> ScenarioResult:

        started = perf_counter()

        simulator = self.factory(
            scenario.assumptions
        )

        experiment = MonteCarloRunner(
            simulator=simulator,

            config=self.config,

            execution=self.execution
        ).run()

        stats = summarize_experiment(
            experiment,
            funded_drawdown_cents=self.funded_drawdown_cents
        )

        interval = normal_mean_interval(
            (
                trial.net_cash_cents
                for trial in experiment.trials
            ),
            confidence=self.confidence
        )

        return ScenarioResult(
            scenario=scenario,

            seed_plan=self.config.seed_plan,

            statistics=stats,

            cash_interval=interval,

            elapsed_seconds=perf_counter() - started
        )

    def run(
        self,
        *,
        on_progress: SensitivityProgress | None = None
    ) -> SensitivityResult:

        started = perf_counter()

        all_scenarios = (
            self.reference,
            *self.scenarios
        )

        results = []

        for index, scenario in enumerate(all_scenarios):

            result = self.evaluate(scenario)

            results.append(result)

            if on_progress is not None:

                on_progress(
                    scenario.name,
                    index + 1,
                    len(all_scenarios)
                )

        return SensitivityResult(
            reference=results[0],

            scenarios=tuple(results[1:]),

            elapsed_seconds=perf_counter() - started
        )


