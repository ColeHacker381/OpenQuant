from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import ceil, floor, fsum, isfinite, sqrt
from statistics import mean, median, variance

from ..simulation.enums import AccountStatus
from ..simulation.simulator import SimulationStopReason

from .monte_carlo import MonteCarloResult


def safe_ratio(
    numerator: int | float,
    denominator: int | float
) -> float | None:

    if denominator == 0:
        return None

    return numerator / denominator


def quantile(
    values: Sequence[float],
    probability: float
) -> float:

    if not values:
        raise ValueError("Cannot quantify an empty distribution")

    if (
        type(probability) not in (int, float)
        or not isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Probability must be in [0, 1]")

    ordered = sorted(values)

    position = (len(ordered) - 1) * probability

    lower = floor(position)
    upper = ceil(position)

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )

@dataclass(frozen=True)
class DistributionStatistics:

    count: int

    total: float

    mean: float

    median: float

    sample_variance: float | None

    standard_deviation: float | None

    standard_error: float | None

    skewness: float | None

    minimum: float

    maximum: float

    p05: float

    p25: float

    p75: float

    p95: float

    p99: float

def summarize_distribution(
    values: Iterable[int | float]
) -> DistributionStatistics:

    data = tuple(values)

    if not data:
        raise ValueError("Distribution cannot be empty")

    if any(
        type(value) not in (int, float)
        or not isfinite(value)
        for value in data
    ):
        raise ValueError("Distribution must contain finite numbers")

    count = len(data)

    average = mean(data)

    sample_variance = (
        variance(data)
        if count > 1
        else None
    )

    standard_deviation = (
        sqrt(sample_variance)
        if sample_variance is not None
        else None
    )

    standard_error = (
        standard_deviation / sqrt(count)
        if standard_deviation is not None
        else None
    )

    population_variance = (
        fsum(
            (value - average) ** 2
            for value in data
        ) / count
    )

    if population_variance == 0:
        skewness = None

    else:
        third_moment = (
            fsum(
                (value - average) ** 3
                for value in data
            ) / count
        )

        skewness = (
            third_moment
            / population_variance ** 1.5
        )

    return DistributionStatistics(
        count=count,
        total=sum(data),
        mean=average,
        median=median(data),
        sample_variance=sample_variance,
        standard_deviation=standard_deviation,
        standard_error=standard_error,
        skewness=skewness,
        minimum=min(data),
        maximum=max(data),
        p05=quantile(data, 0.05),
        p25=quantile(data, 0.25),
        p75=quantile(data, 0.75),
        p95=quantile(data, 0.95),
        p99=quantile(data, 0.99)
    )

@dataclass(frozen=True)
class DownsideStatistics:

    loss_probability: float

    break_even_probability: float

    profit_probability: float

    mean_loss_cents: float | None

    mean_profit_cents: float | None

    value_at_risk_95_cents: float

    expected_shortfall_95_cents: float

def expected_shortfall(
    cash_outcomes: Sequence[int | float],
    tail_probability: float = 0.05
) -> float:

    if not cash_outcomes:
        raise ValueError("Cash outcomes cannot be empty")

    if (
        type(tail_probability) not in (int, float)
        or not isfinite(tail_probability)
        or not 0 < tail_probability <= 1
    ):
        raise ValueError("Invalid tail probability")

    losses = sorted(
        (-value for value in cash_outcomes),
        reverse=True
    )

    mass = len(losses) * tail_probability

    whole = floor(mass)

    fractional = mass - whole

    total = sum(losses[:whole])

    if fractional > 0:
        total += fractional * losses[whole]

    return total / mass

def summarize_downside(
    cash_outcomes: Sequence[int | float]
) -> DownsideStatistics:

    if not cash_outcomes:
        raise ValueError("Cash outcomes cannot be empty")

    negative = [
        value
        for value in cash_outcomes
        if value < 0
    ]

    positive = [
        value
        for value in cash_outcomes
        if value > 0
    ]

    count = len(cash_outcomes)

    break_even = count - len(negative) - len(positive)

    return DownsideStatistics(
        loss_probability=len(negative) / count,

        break_even_probability=break_even / count,

        profit_probability=len(positive) / count,

        mean_loss_cents=(
            -mean(negative)
            if negative
            else None
        ),

        mean_profit_cents=(
            mean(positive)
            if positive
            else None
        ),

        value_at_risk_95_cents=quantile(
            [-value for value in cash_outcomes],
            0.95
        ),

        expected_shortfall_95_cents=expected_shortfall(
            cash_outcomes,
            0.05
        )
    )

@dataclass(frozen=True)
class EconomicStatistics:

    total_expenses_cents: int

    total_payout_revenue_cents: int

    total_cash_received_cents: int

    total_net_cash_cents: int

    expected_expenses_cents: float

    expected_payout_revenue_cents: float

    expected_net_cash_cents: float

    revenue_to_expense_ratio: float | None

    return_on_expenses: float | None


@dataclass(frozen=True)
class EvaluationStatistics:

    accounts_with_evaluations: int

    evaluation_attempts: int

    passed_accounts: int

    failed_accounts: int

    unfinished_accounts: int

    pass_probability: float | None

    failure_probability: float | None

    unfinished_probability: float | None

    pass_rate_per_attempt: float | None


@dataclass(frozen=True)
class FundingStatistics:

    funded_accounts: int

    activation_probability: float

    acquisition_expenses_cents: int

    cost_per_funded_account_cents: float | None

    cost_per_drawdown_dollar: float | None

    median_days_to_funding: float | None


@dataclass(frozen=True)
class PayoutStatistics:

    accounts_receiving_payouts: int

    total_payouts: int

    payout_probability: float

    payout_probability_given_funding: float | None

    expected_payout_count: float

    mean_revenue_given_funding_cents: float | None

    mean_revenue_given_payout_cents: float | None

    mean_cash_per_payout_cents: float | None

    median_days_to_first_payout: float | None

    first_payout_within_30_days: float

    first_payout_within_60_days: float

    first_payout_within_90_days: float

@dataclass(frozen=True)
class EfficiencyStatistics:

    total_trades: int

    total_sessions: int

    total_elapsed_days: float

    opportunities_available: int

    opportunities_inspected: int

    opportunities_executed: int

    authorization_rejections: int

    risk_policy_skips: int

    session_policy_skips: int

    trade_limit_stops: int

    profit_target_stops: int

    loss_limit_stops: int

    trade_utilization: float | None

    expected_trades_per_account: float

    expected_sessions_per_account: float

    cash_per_trade_cents: float | None

    cash_per_session_cents: float | None

    cash_per_elapsed_day_cents: float | None

    cash_per_opportunity_cents: float | None


@dataclass(frozen=True)
class LifecycleStatistics:

    active_accounts: int

    closed_accounts: int

    terminated_accounts: int

    awaiting_activation_accounts: int

    live_accounts_reached: int

    live_probability: float

    total_resets: int

    termination_reasons: tuple[tuple[str, int], ...]

    stop_reasons: tuple[tuple[str, int], ...]

    horizon_reached: int

    source_exhausted: int

@dataclass(frozen=True)
class ResearchStatistics:

    trial_count: int

    cash_distribution: DistributionStatistics

    downside: DownsideStatistics

    economics: EconomicStatistics

    evaluation: EvaluationStatistics

    funding: FundingStatistics

    payouts: PayoutStatistics

    efficiency: EfficiencyStatistics

    lifecycle: LifecycleStatistics

def summarize_experiment(
    experiment: MonteCarloResult,
    *,
    funded_drawdown_cents: int | None = None
) -> ResearchStatistics:

    simulations = experiment.simulations

    if not simulations:
        raise ValueError("Experiment contains no trials")

    if funded_drawdown_cents is not None and (
        type(funded_drawdown_cents) is not int
        or funded_drawdown_cents <= 0
    ):
        raise ValueError("Invalid funded drawdown")

    accounts = tuple(
        simulation.lifecycle
        for simulation in simulations
    )

    count = len(accounts)

    cash = [
        account.net_cash_cents
        for account in accounts
    ]

    total_cash = sum(cash)

    total_expenses = sum(
        account.expenses_cents
        for account in accounts
    )

    total_received = sum(
        account.cash_received_cents
        for account in accounts
    )

    total_payout_revenue = sum(
        account.payout_revenue_cents
        for account in accounts
    )

    if total_cash != total_received - total_expenses:
        raise ValueError("Experiment cash conservation failed")

    # ==============================================
    # Economic statistics
    # ==============================================

    economics = EconomicStatistics(
        total_expenses_cents=total_expenses,

        total_payout_revenue_cents=total_payout_revenue,

        total_cash_received_cents=total_received,

        total_net_cash_cents=total_cash,

        expected_expenses_cents=total_expenses / count,

        expected_payout_revenue_cents=(
            total_payout_revenue / count
        ),

        expected_net_cash_cents=total_cash / count,

        revenue_to_expense_ratio=safe_ratio(
            total_received,
            total_expenses
        ),

        return_on_expenses=safe_ratio(
            total_cash,
            total_expenses
        )
    )

    # ==============================================
    # Evaluation statistics
    # ==============================================

    evaluated = [
        account
        for account in accounts
        if account.evaluation_attempts > 0
    ]

    passed = [
        account
        for account in evaluated
        if account.evaluation_passed
    ]

    failed = [
        account
        for account in evaluated

        if not account.evaluation_passed
        and account.status is AccountStatus.TERMINATED
    ]

    unfinished = (
        len(evaluated)
        - len(passed)
        - len(failed)
    )

    attempts = sum(
        account.evaluation_attempts
        for account in evaluated
    )

    evaluation = EvaluationStatistics(
        accounts_with_evaluations=len(evaluated),

        evaluation_attempts=attempts,

        passed_accounts=len(passed),

        failed_accounts=len(failed),

        unfinished_accounts=unfinished,

        pass_probability=safe_ratio(
            len(passed),
            len(evaluated)
        ),

        failure_probability=safe_ratio(
            len(failed),
            len(evaluated)
        ),

        unfinished_probability=safe_ratio(
            unfinished,
            len(evaluated)
        ),

        pass_rate_per_attempt=safe_ratio(
            len(passed),
            attempts
        )
    )

    # ==============================================
    # Funding statistics
    # ==============================================

    funded = [
        account
        for account in accounts
        if account.reached_funded
    ]

    if any(
        simulation.acquisition_expenses_cents is None
        for simulation in simulations
    ):
        raise ValueError(
            "Missing acquisition expense measurements"
        )

    acquisition_expenses = sum(
        simulation.acquisition_expenses_cents
        for simulation in simulations
    )

    cost_per_funded = safe_ratio(
        acquisition_expenses,
        len(funded)
    )

    cost_per_drawdown = (
        safe_ratio(
            cost_per_funded,
            funded_drawdown_cents
        )

        if cost_per_funded is not None
        and funded_drawdown_cents is not None

        else None
    )

    funding_times = [
        simulation.days_to_funding
        for simulation in simulations
        if simulation.days_to_funding is not None
    ]

    funding = FundingStatistics(
        funded_accounts=len(funded),

        activation_probability=len(funded) / count,

        acquisition_expenses_cents=acquisition_expenses,

        cost_per_funded_account_cents=cost_per_funded,

        cost_per_drawdown_dollar=cost_per_drawdown,

        median_days_to_funding=(
            median(funding_times)
            if funding_times
            else None
        )
    )

    # ==============================================
    # Payout statistics
    # ==============================================

    paid = [
        account
        for account in accounts
        if account.received_payout
    ]

    funded_paid = [
        account
        for account in funded
        if account.received_payout
    ]

    total_payouts = sum(
        account.payout_count
        for account in accounts
    )

    payout_times = [
        simulation.first_payout_elapsed_days
        for simulation in simulations

        if simulation.first_payout_elapsed_days is not None
    ]

    payouts = PayoutStatistics(
        accounts_receiving_payouts=len(paid),

        total_payouts=total_payouts,

        payout_probability=len(paid) / count,

        payout_probability_given_funding=safe_ratio(
            len(funded_paid),
            len(funded)
        ),

        expected_payout_count=total_payouts / count,

        mean_revenue_given_funding_cents=(
            mean(
                account.payout_revenue_cents
                for account in funded
            )

            if funded
            else None
        ),

        mean_revenue_given_payout_cents=(
            mean(
                account.payout_revenue_cents
                for account in paid
            )

            if paid
            else None
        ),

        mean_cash_per_payout_cents=safe_ratio(
            total_payout_revenue,
            total_payouts
        ),

        median_days_to_first_payout=(
            median(payout_times)
            if payout_times
            else None
        ),

        first_payout_within_30_days=(
            sum(days <= 30 for days in payout_times)
            / count
        ),

        first_payout_within_60_days=(
            sum(days <= 60 for days in payout_times)
            / count
        ),

        first_payout_within_90_days=(
            sum(days <= 90 for days in payout_times)
            / count
        )
    )

    # ==============================================
    # Trading and time efficiency
    # ==============================================

    trades = sum(
        account.total_trades
        for account in accounts
    )

    sessions = sum(
        simulation.sessions_consumed
        for simulation in simulations
    )

    elapsed_days = sum(
        account.elapsed_days
        for account in accounts
    )

    available = sum(
        simulation.opportunities_available
        for simulation in simulations
    )

    inspected = sum(
        simulation.opportunities_inspected
        for simulation in simulations
    )

    executed = sum(
        simulation.opportunities_executed
        for simulation in simulations
    )

    rejected = sum(
        simulation.authorization_rejections
        for simulation in simulations
    )

    risk_skips = sum(
        simulation.risk_policy_skips
        for simulation in simulations
    )

    policy_skips = sum(
        simulation.session_policy_skips
        for simulation in simulations
    )

    if inspected != executed + rejected + risk_skips:
        raise ValueError("Opportunity counter mismatch")

    if inspected + policy_skips > available:
        raise ValueError("Available opportunity counter mismatch")

    if trades > executed:
        raise ValueError("Trade counter mismatch")

    efficiency = EfficiencyStatistics(
        total_trades=trades,

        total_sessions=sessions,

        total_elapsed_days=elapsed_days,

        opportunities_available=available,

        opportunities_inspected=inspected,

        opportunities_executed=executed,

        authorization_rejections=rejected,

        risk_policy_skips=risk_skips,

        session_policy_skips=policy_skips,

        trade_limit_stops=sum(
            simulation.sessions_stopped_by_trade_limit
            for simulation in simulations
        ),

        profit_target_stops=sum(
            simulation.sessions_stopped_by_profit_target
            for simulation in simulations
        ),

        loss_limit_stops=sum(
            simulation.sessions_stopped_by_loss_limit
            for simulation in simulations
        ),

        trade_utilization=safe_ratio(
            executed,
            available
        ),

        expected_trades_per_account=trades / count,

        expected_sessions_per_account=sessions / count,

        cash_per_trade_cents=safe_ratio(
            total_cash,
            trades
        ),

        cash_per_session_cents=safe_ratio(
            total_cash,
            sessions
        ),

        cash_per_elapsed_day_cents=safe_ratio(
            total_cash,
            elapsed_days
        ),

        cash_per_opportunity_cents=safe_ratio(
            total_cash,
            available
        )
    )

    # ==============================================
    # Lifecycle status
    # ==============================================

    statuses = Counter(
        account.status
        for account in accounts
    )

    termination_reasons = Counter(
        account.termination_reason.value
        for account in accounts
        if account.termination_reason is not None
    )

    stop_reasons = Counter(
        simulation.stop_reason.value
        for simulation in simulations
    )

    live = sum(
        account.reached_live
        for account in accounts
    )

    lifecycle = LifecycleStatistics(
        active_accounts=statuses[AccountStatus.ACTIVE],

        closed_accounts=statuses[AccountStatus.CLOSED],

        terminated_accounts=statuses[
            AccountStatus.TERMINATED
        ],

        awaiting_activation_accounts=statuses[
            AccountStatus.AWAITING_ACTIVATION
        ],

        live_accounts_reached=live,

        live_probability=live / count,

        total_resets=sum(
            account.reset_count
            for account in accounts
        ),

        termination_reasons=tuple(
            sorted(termination_reasons.items())
        ),

        stop_reasons=tuple(
            sorted(stop_reasons.items())
        ),

        horizon_reached=stop_reasons[
            SimulationStopReason.HORIZON_REACHED.value
        ],

        source_exhausted=stop_reasons[
            SimulationStopReason.SOURCE_EXHAUSTED.value
        ]
    )

    return ResearchStatistics(
        trial_count=count,

        cash_distribution=summarize_distribution(cash),

        downside=summarize_downside(cash),

        economics=economics,

        evaluation=evaluation,

        funding=funding,

        payouts=payouts,

        efficiency=efficiency,

        lifecycle=lifecycle
    )

