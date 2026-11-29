from fractions import Fraction

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from openquant.simulation.money import (
    dollars_to_cents
)

from openquant.research import (
    FundedObjectiveRequest,
    generate_evaluation_objectives,
    generate_funded_objectives,
    generate_risk_reward_candidates,
    build_objective_risk_axis
)

from openquant.research.reporting import money


REWARD_RISK = Fraction(38, 25)

COMMISSION_CENTS = 500


def print_objectives(
    name,
    objectives,
    rules
):

    print("\n" + "=" * 72)
    print(name)
    print("=" * 72)

    drawdown = dollars_to_cents(
        rules.drawdown.amount
    )

    daily_loss = (
        dollars_to_cents(
            rules.daily_loss.amount
        )

        if rules.daily_loss is not None

        else None
    )

    all_candidates = []

    for objective in objectives:

        candidates = generate_risk_reward_candidates(
            objective,

            reward_risk=REWARD_RISK,

            drawdown_cents=drawdown,

            commission_cents=COMMISSION_CENTS,

            daily_loss_cents=daily_loss,

            drawdown_breach_on_equal=(
                rules.drawdown.breach_on_equal
            ),

            daily_loss_breach_on_equal=(
                rules.daily_loss.breach_on_equal
                if rules.daily_loss is not None
                else True
            )
        )

        all_candidates.extend(candidates)

        print(
            f"\nPlanned winning days: "
            f"{objective.planned_winning_days}"
        )

        print(
            "Daily net target: "
            f"{money(objective.daily_net_target_cents)}"
        )

        print(
            "Projected total profit: "
            f"{money(objective.projected_net_profit_cents)}"
        )

        print(
            "Projected consistency: "
            f"{float(objective.projected_consistency):.2%}"
        )

        for candidate in candidates:

            flags = []

            if candidate.breaches_initial_drawdown:
                flags.append("DRAWDOWN")

            if candidate.breaches_initial_daily_loss:
                flags.append("DAILY LOSS")

            if not candidate.reaches_daily_target:
                flags.append("BELOW TARGET")

            diagnostic = (
                ", ".join(flags)
                if flags
                else "No initial boundary conflict"
            )

            print(
                f"  Risk {money(candidate.risk_cents):>10} "
                f"| Net win {money(candidate.net_reward_cents):>10} "
                f"| Drawdown fraction "
                f"{float(candidate.fraction_of_drawdown):>7.2%} "
                f"| {diagnostic}"
            )

    return tuple(all_candidates)


def main():

    revision = build_revision()

    ruleset = revision.firm.ruleset

    print("OPENQUANT FIRM OBJECTIVE GENERATOR")

    print("=" * 72)

    print(f"Firm: {revision.firm.name}")

    print(f"Account: {ruleset.account_name}")

    print(
        f"Assumed reward/risk: "
        f"{float(REWARD_RISK):.2f}"
    )

    print(
        f"Assumed commission: "
        f"{money(COMMISSION_CENTS)}"
    )

    evaluation_objectives = (
        generate_evaluation_objectives(
            ruleset.evaluation,
            maximum_planned_days=8
        )
    )

    evaluation_candidates = print_objectives(
        "EVALUATION OBJECTIVES",

        evaluation_objectives,

        ruleset.evaluation
    )

    funded_candidates = []

    # Illustrative gross payout objectives.
    for withdrawal in (500, 1000, 1500):

        payout = ruleset.funded.payout

        withdrawal_cents = withdrawal * 100

        if withdrawal_cents < dollars_to_cents(
            payout.minimum_amount
        ):
            continue

        caps = (
            payout.maximum_amount,
            payout.maximum_total_payouts
        )

        if any(
            cap is not None
            and withdrawal_cents > dollars_to_cents(cap)

            for cap in caps
        ):
            continue

        request = FundedObjectiveRequest(
            desired_gross_payout_cents=(
                withdrawal_cents
            ),

            reserve_above_start_cents=100_000,

            maximum_planned_days=10
        )

        objectives = generate_funded_objectives(
            ruleset.funded,

            starting_balance_cents=(
                ruleset.account_size * 100
            ),

            request=request
        )

        funded_candidates.extend(
            print_objectives(
                f"FUNDED OBJECTIVES — ${withdrawal:,} WITHDRAWAL",

                objectives,

                ruleset.funded
            )
        )

    evaluation_axis = build_objective_risk_axis(
        "evaluation_risk_cents",

        evaluation_candidates,

        extra_risks_cents=(
            10_000,
            30_000
        )
    )

    funded_axis = build_objective_risk_axis(
        "funded_risk_cents",

        tuple(funded_candidates),

        extra_risks_cents=(
            15_000,
            40_000
        )
    )

    print("\n" + "=" * 72)
    print("GENERATED PARAMETER AXES")
    print("=" * 72)

    for axis in (
        evaluation_axis,
        funded_axis
    ):

        print(f"\n{axis.name}")

        print(f"Unique values: {len(axis.values)}")

        print(
            ", ".join(
                money(value)
                for value in axis.values
            )
        )

    print("\nREFERENCE SYNTHETIC POLICY")

    print("Evaluation risk: $300.00")

    print("Funded risk: $400.00")

    print("Evaluation maximum trades/session: 1")

    print("Funded maximum trades/session: unrestricted")


if __name__ == "__main__":
    main()