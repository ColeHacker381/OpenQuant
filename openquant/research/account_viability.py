from enum import Enum

from ..execution import (
    calculate_contract_risk
)


class AccountViability(str, Enum):

    TRADABLE = "tradable"

    RISK_STRANDED = "risk_stranded"

    INACTIVE = "inactive"


def classify_account_viability(
    account,
    execution_config,
    *,
    minimum_stop_ticks: int,
    reserve_cents: int = 1
) -> AccountViability:

    if (
        type(minimum_stop_ticks) is not int
        or minimum_stop_ticks < 1
    ):
        raise ValueError("Invalid minimum stop")

    if (
        type(reserve_cents) is not int
        or reserve_cents < 0
    ):
        raise ValueError("Invalid reserve")

    if not account.is_active:

        return AccountViability.INACTIVE

    remaining = account.remaining_drawdown_cents

    if remaining is None:

        return AccountViability.TRADABLE

    required = calculate_contract_risk(
        execution_config,
        minimum_stop_ticks
    ).all_in_cents

    available = max(
        0,
        remaining - reserve_cents
    )

    if available < required:

        return AccountViability.RISK_STRANDED

    return AccountViability.TRADABLE