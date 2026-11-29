from .statistics import ResearchStatistics


def money(value: int | float | None) -> str:

    if value is None:
        return "N/A"

    return (
        f"-${abs(value) / 100:,.2f}"
        if value < 0
        else f"${value / 100:,.2f}"
    )


def percentage(value: float | None) -> str:

    return (
        "N/A"
        if value is None
        else f"{value:.2%}"
    )


def number(
    value: int | float | None,
    precision: int = 2
) -> str:

    return (
        "N/A"
        if value is None
        else f"{value:,.{precision}f}"
    )


def format_research_report(
    stats: ResearchStatistics,
    *,
    title: str = "OPENQUANT RESEARCH REPORT"
) -> str:

    e = stats.economics
    v = stats.evaluation
    f = stats.funding
    p = stats.payouts
    d = stats.downside
    c = stats.cash_distribution
    t = stats.efficiency
    l = stats.lifecycle

    lines = [
        title,
        "=" * 72,
        f"Trials: {stats.trial_count:,}",

        "\nECONOMIC PERFORMANCE",
        "-" * 72,
        f"Expected net cash: {money(e.expected_net_cash_cents)}",
        f"Expected expenses: {money(e.expected_expenses_cents)}",
        f"Expected payout revenue: {money(e.expected_payout_revenue_cents)}",
        f"Total net cash: {money(e.total_net_cash_cents)}",
        f"Total expenses: {money(e.total_expenses_cents)}",
        f"Return on expenses: {percentage(e.return_on_expenses)}",
        f"Revenue / expenses: {number(e.revenue_to_expense_ratio)}",

        "\nEVALUATION AND FUNDING",
        "-" * 72,
        f"Evaluation attempts: {v.evaluation_attempts:,}",
        f"Evaluation pass rate: {percentage(v.pass_probability)}",
        f"Pass rate per attempt: {percentage(v.pass_rate_per_attempt)}",
        f"Failure probability: {percentage(v.failure_probability)}",
        f"Unfinished probability: {percentage(v.unfinished_probability)}",
        f"Funding probability: {percentage(f.activation_probability)}",
        f"Cost per funded account: {money(f.cost_per_funded_account_cents)}",
        f"Cost per dollar of drawdown: {number(f.cost_per_drawdown_dollar, 3)}",
        f"Median days to funding: {number(f.median_days_to_funding)}",

        "\nPAYOUT PERFORMANCE",
        "-" * 72,
        f"Accounts receiving payouts: {p.accounts_receiving_payouts:,}",
        f"Payout probability: {percentage(p.payout_probability)}",
        f"Payout probability given funding: {percentage(p.payout_probability_given_funding)}",
        f"Mean revenue given funding: {money(p.mean_revenue_given_funding_cents)}",
        f"Mean revenue given payout: {money(p.mean_revenue_given_payout_cents)}",
        f"Mean cash per payout: {money(p.mean_cash_per_payout_cents)}",
        f"Expected payout count: {number(p.expected_payout_count, 3)}",
        f"Median days to first payout: {number(p.median_days_to_first_payout)}",
        f"Observed payout within 30 days: {percentage(p.first_payout_within_30_days)}",
        f"Observed payout within 60 days: {percentage(p.first_payout_within_60_days)}",
        f"Observed payout within 90 days: {percentage(p.first_payout_within_90_days)}",

        "\nCASH DISTRIBUTION AND DOWNSIDE RISK",
        "-" * 72,
        f"Profit probability: {percentage(d.profit_probability)}",
        f"Break-even probability: {percentage(d.break_even_probability)}",
        f"Loss probability: {percentage(d.loss_probability)}",
        f"Conditional mean loss: {money(d.mean_loss_cents)}",
        f"Conditional mean profit: {money(d.mean_profit_cents)}",
        f"Standard deviation: {money(c.standard_deviation)}",
        f"Standard error of mean EV: {money(c.standard_error)}",
        f"Skewness: {number(c.skewness, 3)}",
        f"Minimum outcome: {money(c.minimum)}",
        f"5th percentile: {money(c.p05)}",
        f"25th percentile: {money(c.p25)}",
        f"Median outcome: {money(c.median)}",
        f"75th percentile: {money(c.p75)}",
        f"95th percentile: {money(c.p95)}",
        f"99th percentile: {money(c.p99)}",
        f"Maximum outcome: {money(c.maximum)}",
        f"95% loss VaR: {money(d.value_at_risk_95_cents)}",
        f"95% expected shortfall: {money(d.expected_shortfall_95_cents)}",

        "\nTRADING AND TIME EFFICIENCY",
        "-" * 72,
        f"Total trades: {t.total_trades:,}",
        f"Mean trades per account: {number(t.expected_trades_per_account)}",
        f"Mean sessions per account: {number(t.expected_sessions_per_account)}",
        f"Available opportunities: {t.opportunities_available:,}",
        f"Executed opportunities: {t.opportunities_executed:,}",
        f"Trade utilization: {percentage(t.trade_utilization)}",
        f"Authorization rejections: {t.authorization_rejections:,}",
        f"Risk policy skips: {t.risk_policy_skips:,}",
        f"Session policy skips: {t.session_policy_skips:,}",
        f"Trade limit stops: {t.trade_limit_stops:,}",
        f"Profit target stops: {t.profit_target_stops:,}",
        f"Loss limit stops: {t.loss_limit_stops:,}",
        f"Cash per trade: {money(t.cash_per_trade_cents)}",
        f"Cash per session: {money(t.cash_per_session_cents)}",
        f"Cash per account-day: {money(t.cash_per_elapsed_day_cents)}",
        f"Cash per available opportunity: {money(t.cash_per_opportunity_cents)}",

        "\nLIFECYCLE OUTCOMES",
        "-" * 72,
        f"Active accounts: {l.active_accounts:,}",
        f"Closed accounts: {l.closed_accounts:,}",
        f"Terminated accounts: {l.terminated_accounts:,}",
        f"Awaiting activation: {l.awaiting_activation_accounts:,}",
        f"Reached live: {l.live_accounts_reached:,}",
        f"Total resets: {l.total_resets:,}",
        f"Horizon reached: {l.horizon_reached:,}",
        f"Source exhausted: {l.source_exhausted:,}",
        f"Final termination reasons: {dict(l.termination_reasons)}",
        f"Simulation stop reasons: {dict(l.stop_reasons)}"
    ]

    return "\n".join(lines)