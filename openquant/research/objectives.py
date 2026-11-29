from dataclasses import dataclass
from fractions import Fraction

from ..propfirm.ruleset import (
    EvaluationRules,
    FundedRules,
    ConsistencyWindow
)

from ..simulation.money import dollars_to_cents

from .parameters import ParameterAxis


def ceil_fraction(value: Fraction) -> int:

    return -(
        -value.numerator // value.denominator
    )


def require_positive_int(value, name):

    if type(value) is not int or value <= 0:

        raise ValueError(
            f"{name} must be a positive integer"
        )


def require_nonnegative_int(value, name):

    if type(value) is not int or value < 0:

        raise ValueError(
            f"{name} must be a nonnegative integer"
        )


def consistency_minimum_days(rules) -> int:

    if rules is None:
        return 1

    ratio = Fraction(
        str(rules.maximum_ratio)
    )

    if not 0 < ratio <= 1:

        raise ValueError(
            "Invalid consistency ratio"
        )

    return ceil_fraction(
        Fraction(1) / ratio
    )


@dataclass(frozen=True)
class ProfitObjective:

    planned_winning_days: int

    required_profit_cents: int

    daily_net_target_cents: int

    projected_net_profit_cents: int

    excess_profit_cents: int

    projected_consistency: Fraction

def build_equal_day_objectives(
    *,
    required_profit_cents: int,
    minimum_days: int,
    maximum_days: int,
    minimum_daily_profit_cents: int = 0
) -> tuple[ProfitObjective, ...]:

    require_positive_int(
        required_profit_cents,
        "Required profit"
    )

    require_positive_int(
        minimum_days,
        "Minimum days"
    )

    require_positive_int(
        maximum_days,
        "Maximum days"
    )

    require_nonnegative_int(
        minimum_daily_profit_cents,
        "Minimum daily profit"
    )

    objectives = []

    for days in range(
        minimum_days,
        maximum_days + 1
    ):

        daily_target = max(
            minimum_daily_profit_cents,

            ceil_fraction(
                Fraction(
                    required_profit_cents,
                    days
                )
            )
        )

        projected_profit = daily_target * days

        objectives.append(
            ProfitObjective(
                planned_winning_days=days,

                required_profit_cents=(
                    required_profit_cents
                ),

                daily_net_target_cents=(
                    daily_target
                ),

                projected_net_profit_cents=(
                    projected_profit
                ),

                excess_profit_cents=(
                    projected_profit
                    - required_profit_cents
                ),

                projected_consistency=Fraction(
                    1,
                    days
                )
            )
        )

    return tuple(objectives)

def generate_evaluation_objectives(
    rules: EvaluationRules,
    *,
    maximum_planned_days: int = 10
) -> tuple[ProfitObjective, ...]:

    if not isinstance(rules, EvaluationRules):

        raise TypeError(
            "Expected EvaluationRules"
        )

    require_positive_int(
        maximum_planned_days,
        "Maximum planned days"
    )

    minimum_days = max(
        1,
        rules.minimum_trading_days,
        consistency_minimum_days(
            rules.consistency
        )
    )

    maximum_days = maximum_planned_days

    if rules.maximum_trading_days is not None:

        maximum_days = min(
            maximum_days,
            rules.maximum_trading_days
        )

    if rules.maximum_calendar_days is not None:

        maximum_days = min(
            maximum_days,
            rules.maximum_calendar_days
        )

    if maximum_days < minimum_days:

        return ()

    return build_equal_day_objectives(
        required_profit_cents=dollars_to_cents(
            rules.profit_target
        ),

        minimum_days=minimum_days,

        maximum_days=maximum_days
    )

@dataclass(frozen=True)
class FundedObjectiveRequest:

    desired_gross_payout_cents: int

    reserve_above_start_cents: int = 0

    maximum_planned_days: int = 15

    def __post_init__(self):

        require_positive_int(
            self.desired_gross_payout_cents,
            "Desired gross payout"
        )

        require_nonnegative_int(
            self.reserve_above_start_cents,
            "Reserve above starting balance"
        )

        require_positive_int(
            self.maximum_planned_days,
            "Maximum planned days"
        )

def required_funded_profit(
    rules: FundedRules,
    starting_balance_cents: int,
    request: FundedObjectiveRequest
) -> int:

    require_positive_int(
        starting_balance_cents,
        "Starting balance"
    )

    payout = rules.payout

    withdrawal = (
        request.desired_gross_payout_cents
    )

    minimum = dollars_to_cents(
        payout.minimum_amount
    )

    if withdrawal < minimum:

        raise ValueError(
            "Desired payout below minimum amount"
        )

    for cap in (
        payout.maximum_amount,
        payout.maximum_total_payouts
    ):

        if cap is not None and (
            withdrawal > dollars_to_cents(cap)
        ):

            raise ValueError(
                "Desired payout exceeds payout cap"
            )

    reserve = request.reserve_above_start_cents

    if payout.minimum_balance_after_payout is not None:

        mandatory_reserve = (
            dollars_to_cents(
                payout.minimum_balance_after_payout
            )
            - starting_balance_cents
        )

        reserve = max(
            reserve,
            mandatory_reserve
        )

    required = withdrawal + reserve

    if payout.maximum_withdrawal_ratio is not None:

        ratio = Fraction(
            str(payout.maximum_withdrawal_ratio)
        )

        if not 0 < ratio <= 1:

            raise ValueError(
                "Invalid withdrawal ratio"
            )

        required = max(
            required,

            ceil_fraction(
                Fraction(withdrawal) / ratio
            )
        )

    return required

def generate_funded_objectives(
    rules: FundedRules,
    *,
    starting_balance_cents: int,
    request: FundedObjectiveRequest
) -> tuple[ProfitObjective, ...]:

    if not isinstance(rules, FundedRules):

        raise TypeError(
            "Expected FundedRules"
        )

    payout = rules.payout

    required = required_funded_profit(
        rules,
        starting_balance_cents,
        request
    )

    minimum_days = max(
        1,
        payout.minimum_trading_days,
        payout.minimum_profitable_days,

        consistency_minimum_days(
            payout.consistency
        ),

        consistency_minimum_days(
            rules.consistency
        )
    )

    minimum_daily_profit = (
        dollars_to_cents(
            payout.profitable_day_threshold
        )

        if payout.minimum_profitable_days > 0

        else 0
    )

    return build_equal_day_objectives(
        required_profit_cents=required,

        minimum_days=minimum_days,

        maximum_days=request.maximum_planned_days,

        minimum_daily_profit_cents=(
            minimum_daily_profit
        )
    )

@dataclass(frozen=True)
class RiskRewardCandidate:

    risk_cents: int

    reward_risk: Fraction

    gross_reward_cents: int

    net_reward_cents: int

    net_loss_cents: int

    fraction_of_drawdown: Fraction

    reaches_daily_target: bool

    breaches_initial_drawdown: bool

    breaches_initial_daily_loss: bool | None


def generate_risk_reward_candidates(
    objective: ProfitObjective,
    *,
    reward_risk: Fraction,
    drawdown_cents: int,
    commission_cents: int = 0,
    daily_loss_cents: int | None = None,
    drawdown_breach_on_equal: bool = True,
    daily_loss_breach_on_equal: bool = True,
    multipliers: tuple[Fraction, ...] = (
        Fraction(3, 4),
        Fraction(1),
        Fraction(5, 4)
    )
) -> tuple[RiskRewardCandidate, ...]:

    require_positive_int(
        drawdown_cents,
        "Drawdown"
    )

    require_nonnegative_int(
        commission_cents,
        "Commission"
    )

    if daily_loss_cents is not None:

        require_positive_int(
            daily_loss_cents,
            "Daily loss"
        )

    if (
        not isinstance(reward_risk, Fraction)
        or reward_risk <= 0
    ):
        raise ValueError("Invalid reward/risk ratio")

    if not multipliers:

        raise ValueError(
            "At least one risk multiplier is required"
        )

    if any(
        not isinstance(multiplier, Fraction)
        or multiplier <= 0
        for multiplier in multipliers
    ):

        raise ValueError("Invalid risk multiplier")

    base_risk = (
        Fraction(
            objective.daily_net_target_cents
            + commission_cents
        )
        / reward_risk
    )

    candidates = {}

    for multiplier in multipliers:

        risk = ceil_fraction(
            base_risk * multiplier
        )

        gross_reward = int(
            risk * reward_risk
        )

        net_reward = (
            gross_reward - commission_cents
        )

        net_loss = risk + commission_cents

        drawdown_breach = (
            net_loss >= drawdown_cents
            if drawdown_breach_on_equal
            else net_loss > drawdown_cents
        )

        daily_loss_breach = None

        if daily_loss_cents is not None:

            daily_loss_breach = (
                net_loss >= daily_loss_cents

                if daily_loss_breach_on_equal

                else net_loss > daily_loss_cents
            )

        candidates[risk] = RiskRewardCandidate(
            risk_cents=risk,

            reward_risk=reward_risk,

            gross_reward_cents=gross_reward,

            net_reward_cents=net_reward,

            net_loss_cents=net_loss,

            fraction_of_drawdown=Fraction(
                risk,
                drawdown_cents
            ),

            reaches_daily_target=(
                net_reward
                >= objective.daily_net_target_cents
            ),

            breaches_initial_drawdown=(
                drawdown_breach
            ),

            breaches_initial_daily_loss=(
                daily_loss_breach
            )
        )

    return tuple(
        candidates[risk]
        for risk in sorted(candidates)
    )


def build_objective_risk_axis(
    name: str,
    candidates: tuple[RiskRewardCandidate, ...],
    *,
    extra_risks_cents: tuple[int, ...] = (),
    exclude_initial_drawdown_breaches: bool = True
) -> ParameterAxis:

    for risk in extra_risks_cents:

        require_positive_int(
            risk,
            "Extra risk"
        )

    values = set(extra_risks_cents)

    for candidate in candidates:

        if (
            exclude_initial_drawdown_breaches

            and candidate.breaches_initial_drawdown
        ):

            continue

        values.add(candidate.risk_cents)

    if not values:

        raise ValueError(
            "No candidate risk values remain"
        )

    return ParameterAxis(
        name=name,
        values=tuple(sorted(values))
    )