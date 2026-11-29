from dataclasses import dataclass
from collections.abc import Iterable
from math import ceil, isfinite, sqrt
from random import Random
from statistics import NormalDist, mean, stdev

from .statistics import quantile, safe_ratio
from .monte_carlo import MonteCarloResult


def validate_confidence(confidence: float) -> None:

    if (
        type(confidence) not in (int, float)
        or not isfinite(confidence)
        or not 0 < confidence < 1
    ):
        raise ValueError(
            "Confidence must be between zero and one"
        )


def validate_sample(
    values: Iterable[int | float]
) -> tuple[int | float, ...]:

    data = tuple(values)

    if not data:
        raise ValueError("Sample cannot be empty")

    if any(
        type(value) not in (int, float)
        or not isfinite(value)
        for value in data
    ):
        raise ValueError(
            "Sample must contain finite numbers"
        )

    return data


def critical_value(confidence: float) -> float:

    validate_confidence(confidence)

    return NormalDist().inv_cdf(
        (1 + confidence) / 2
    )

@dataclass(frozen=True)
class ConfidenceInterval:

    estimate: float

    lower: float

    upper: float

    confidence: float

    sample_size: int

    method: str

    @property
    def width(self) -> float:

        return self.upper - self.lower

    @property
    def excludes_zero(self) -> bool:

        return self.lower > 0 or self.upper < 0

    @property
    def significantly_positive(self) -> bool:

        return self.lower > 0

    @property
    def significantly_negative(self) -> bool:

        return self.upper < 0

def wilson_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95
) -> ConfidenceInterval:

    if type(trials) is not int or trials <= 0:
        raise ValueError("Trials must be positive")

    if (
        type(successes) is not int
        or not 0 <= successes <= trials
    ):
        raise ValueError("Invalid success count")

    z = critical_value(confidence)
    p = successes / trials

    denominator = 1 + z**2 / trials

    center = (
        p + z**2 / (2 * trials)
    ) / denominator

    radius = (
        z * sqrt(
            p * (1 - p) / trials
            + z**2 / (4 * trials**2)
        )
    ) / denominator

    return ConfidenceInterval(
        estimate=p,
        lower=max(0.0, center - radius),
        upper=min(1.0, center + radius),
        confidence=confidence,
        sample_size=trials,
        method="wilson"
    )

def normal_mean_interval(
    values: Iterable[int | float],
    confidence: float = 0.95
) -> ConfidenceInterval:

    data = validate_sample(values)

    if len(data) < 2:
        raise ValueError(
            "Mean interval requires at least two observations"
        )

    z = critical_value(confidence)

    estimate = mean(data)

    standard_error = (
        stdev(data) / sqrt(len(data))
    )

    radius = z * standard_error

    return ConfidenceInterval(
        estimate=estimate,
        lower=estimate - radius,
        upper=estimate + radius,
        confidence=confidence,
        sample_size=len(data),
        method="normal_mean"
    )

@dataclass(frozen=True)
class BootstrapConfig:

    resamples: int = 2000

    seed: int = 2026

    confidence: float = 0.95

    def __post_init__(self):

        if (
            type(self.resamples) is not int
            or self.resamples < 100
        ):
            raise ValueError(
                "At least 100 resamples are required"
            )

        if type(self.seed) is not int:
            raise TypeError("Seed must be an integer")

        validate_confidence(self.confidence)


def bootstrap_mean_interval(
    values: Iterable[int | float],
    config: BootstrapConfig = BootstrapConfig()
) -> ConfidenceInterval:

    data = validate_sample(values)

    if len(data) < 2:
        raise ValueError(
            "Bootstrap requires at least two observations"
        )

    rng = Random(config.seed)

    n = len(data)

    means = [
        sum(rng.choices(data, k=n)) / n

        for _ in range(config.resamples)
    ]

    alpha = (1 - config.confidence) / 2

    return ConfidenceInterval(
        estimate=mean(data),

        lower=quantile(means, alpha),

        upper=quantile(means, 1 - alpha),

        confidence=config.confidence,

        sample_size=n,

        method="bootstrap_percentile_mean"
    )

def align_trials(
    control: MonteCarloResult,
    candidate: MonteCarloResult
):

    if not control.trials or not candidate.trials:
        raise ValueError("Experiments cannot be empty")

    control_by_seed = {
        trial.seed: trial
        for trial in control.trials
    }

    candidate_by_seed = {
        trial.seed: trial
        for trial in candidate.trials
    }

    if len(control_by_seed) != len(control.trials):
        raise ValueError("Duplicate control seeds")

    if len(candidate_by_seed) != len(candidate.trials):
        raise ValueError("Duplicate candidate seeds")

    if control_by_seed.keys() != candidate_by_seed.keys():
        raise ValueError(
            "Experiments must use identical seed sets"
        )

    return tuple(
        (
            control_by_seed[seed],
            candidate_by_seed[seed]
        )
        for seed in sorted(control_by_seed)
    )

@dataclass(frozen=True)
class PairedComparison:

    trial_count: int

    control_ev_cents: float

    candidate_ev_cents: float

    difference_cents: float

    candidate_better_probability: float

    control_better_probability: float

    identical_probability: float

    normal_interval: ConfidenceInterval

    bootstrap_interval: ConfidenceInterval

    @property
    def statistically_superior(self) -> bool:

        return self.bootstrap_interval.lower > 0

    @property
    def statistically_inferior(self) -> bool:

        return self.bootstrap_interval.upper < 0


def compare_paired(
    control: MonteCarloResult,
    candidate: MonteCarloResult,
    *,
    common_paths_confirmed: bool = False,
    bootstrap: BootstrapConfig = BootstrapConfig()
) -> PairedComparison:

    if common_paths_confirmed is not True:
        raise ValueError(
            "Common market paths must be confirmed"
        )

    pairs = align_trials(control, candidate)

    control_cash = [
        first.net_cash_cents
        for first, second in pairs
    ]

    candidate_cash = [
        second.net_cash_cents
        for first, second in pairs
    ]

    differences = [
        second - first

        for first, second in zip(
            control_cash,
            candidate_cash
        )
    ]

    n = len(differences)

    return PairedComparison(
        trial_count=n,

        control_ev_cents=mean(control_cash),

        candidate_ev_cents=mean(candidate_cash),

        difference_cents=mean(differences),

        candidate_better_probability=(
            sum(value > 0 for value in differences)
            / n
        ),

        control_better_probability=(
            sum(value < 0 for value in differences)
            / n
        ),

        identical_probability=(
            sum(value == 0 for value in differences)
            / n
        ),

        normal_interval=normal_mean_interval(
            differences,
            bootstrap.confidence
        ),

        bootstrap_interval=bootstrap_mean_interval(
            differences,
            bootstrap
        )
    )

@dataclass(frozen=True)
class TailContribution:

    fraction: float

    account_count: int

    payout_revenue_share: float | None

    tail_mean_cash_cents: float

    remaining_mean_cash_cents: float | None


def analyze_upper_tail(
    experiment: MonteCarloResult,
    fraction: float = 0.01
) -> TailContribution:

    if (
        type(fraction) not in (int, float)
        or not isfinite(fraction)
        or not 0 < fraction <= 1
    ):
        raise ValueError("Invalid tail fraction")

    if not experiment.trials:
        raise ValueError("Experiment cannot be empty")

    ordered = sorted(
        experiment.trials,

        key=lambda trial: (
            -trial.net_cash_cents,
            trial.seed
        )
    )

    n = ceil(len(ordered) * fraction)

    tail = ordered[:n]

    remaining = ordered[n:]

    total_revenue = sum(
        trial.simulation.lifecycle.payout_revenue_cents
        for trial in ordered
    )

    tail_revenue = sum(
        trial.simulation.lifecycle.payout_revenue_cents
        for trial in tail
    )

    return TailContribution(
        fraction=fraction,

        account_count=n,

        payout_revenue_share=safe_ratio(
            tail_revenue,
            total_revenue
        ),

        tail_mean_cash_cents=mean(
            trial.net_cash_cents
            for trial in tail
        ),

        remaining_mean_cash_cents=(
            mean(
                trial.net_cash_cents
                for trial in remaining
            )
            if remaining
            else None
        )
    )

def required_sample_size(
    standard_deviation: float,
    margin_of_error: float,
    confidence: float = 0.95
) -> int:

    if (
        type(standard_deviation) not in (int, float)
        or not isfinite(standard_deviation)
        or standard_deviation < 0
    ):
        raise ValueError("Invalid standard deviation")

    if (
        type(margin_of_error) not in (int, float)
        or not isfinite(margin_of_error)
        or margin_of_error <= 0
    ):
        raise ValueError("Invalid margin of error")

    z = critical_value(confidence)

    return max(
        2,
        ceil(
            (
                z * standard_deviation
                / margin_of_error
            ) ** 2
        )
    )

@dataclass(frozen=True)
class ExperimentUncertainty:

    cash_ev_normal: ConfidenceInterval

    cash_ev_bootstrap: ConfidenceInterval

    evaluation_pass: ConfidenceInterval | None

    funding: ConfidenceInterval

    payout: ConfidenceInterval

    payout_given_funding: ConfidenceInterval | None

    profitable: ConfidenceInterval


def analyze_uncertainty(
    experiment: MonteCarloResult,
    bootstrap: BootstrapConfig = BootstrapConfig()
) -> ExperimentUncertainty:

    accounts = [
        trial.simulation.lifecycle
        for trial in experiment.trials
    ]

    count = len(accounts)

    if count < 2:
        raise ValueError(
            "Uncertainty analysis requires at least two trials"
        )

    cash = [
        account.net_cash_cents
        for account in accounts
    ]

    evaluated = [
        account
        for account in accounts
        if account.evaluation_attempts > 0
    ]

    funded = [
        account
        for account in accounts
        if account.reached_funded
    ]

    confidence = bootstrap.confidence

    return ExperimentUncertainty(
        cash_ev_normal=normal_mean_interval(
            cash,
            confidence
        ),

        cash_ev_bootstrap=bootstrap_mean_interval(
            cash,
            bootstrap
        ),

        evaluation_pass=(
            wilson_interval(
                sum(
                    account.evaluation_passed
                    for account in evaluated
                ),
                len(evaluated),
                confidence
            )
            if evaluated
            else None
        ),

        funding=wilson_interval(
            len(funded),
            count,
            confidence
        ),

        payout=wilson_interval(
            sum(
                account.received_payout
                for account in accounts
            ),
            count,
            confidence
        ),

        payout_given_funding=(
            wilson_interval(
                sum(
                    account.received_payout
                    for account in funded
                ),
                len(funded),
                confidence
            )
            if funded
            else None
        ),

        profitable=wilson_interval(
            sum(
                account.profitable
                for account in accounts
            ),
            count,
            confidence
        )
    )

