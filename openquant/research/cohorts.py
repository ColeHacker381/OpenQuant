from fractions import Fraction
from statistics import median


def summarize_cohorts(reports):

    reports = tuple(reports)

    if not reports:

        raise ValueError("No cohort reports")

    # All reports must represent the same
    # strategy configuration except start offset.

    def configuration(report):

        return {
            key: value

            for key, value
            in report["configuration"].items()

            if key != "start_offset"
        }

    reference = configuration(reports[0])

    offsets = set()

    for report in reports:

        if configuration(report) != reference:

            raise ValueError(
                "Mixed cohort configurations"
            )

        offset = report["configuration"]["start_offset"]

        if offset in offsets:

            raise ValueError(
                "Duplicate cohort start offset"
            )

        offsets.add(offset)

        for field in (
            "partition",
            "dataset_fingerprint",
            "index_fingerprint"
        ):

            if report[field] != reports[0][field]:

                raise ValueError(
                    f"Inconsistent cohort provenance: {field}"
                )

    count = len(reports)

    trades = sum(
        report["trade_count"]
        for report in reports
    )

    cash = [
        report["net_external_cash_cents"]
        for report in reports
    ]

    funded = sum(
        report["reached_funded"]
        for report in reports
    )

    paid = sum(
        report["received_payout"]
        for report in reports
    )

    stranded = sum(
        report["viability"] == "risk_stranded"
        for report in reports
    )

    terminated = sum(
        report["status"] == "terminated"
        for report in reports
    )

    wins = sum(
        report["wins"]
        for report in reports
    )

    winning_pnl = sum(
        report["winning_pnl_cents"]
        for report in reports
    )

    losing_pnl = sum(
        report["losing_pnl_cents"]
        for report in reports
    )

    trading_pnl = sum(
        report["trading_pnl_cents"]
        for report in reports
    )

    return {
        "accounts": count,

        "funded_count": funded,

        "payout_count": paid,

        "stranded_count": stranded,

        "terminated_count": terminated,

        "funding_rate": Fraction(funded, count),

        "payout_rate": Fraction(paid, count),

        "stranded_rate": Fraction(stranded, count),

        "payout_given_funded": (
            Fraction(paid, funded)

            if funded else None
        ),

        "positive_cash_rate": Fraction(
            sum(value > 0 for value in cash),
            count
        ),

        "negative_cash_rate": Fraction(
            sum(value < 0 for value in cash),
            count
        ),

        "net_cash_cents": sum(cash),

        "expected_cash_cents": Fraction(
            sum(cash),
            count
        ),

        "median_cash_cents": median(cash),

        "best_cash_cents": max(cash),

        "worst_cash_cents": min(cash),

        "trading_pnl_cents": trading_pnl,

        "trades": trades,

        "win_rate": (
            Fraction(wins, trades)

            if trades else None
        ),

        "expectancy_cents": (
            Fraction(trading_pnl, trades)

            if trades else None
        ),

        "profit_factor": (
            Fraction(winning_pnl, abs(losing_pnl))

            if losing_pnl else (
                float("inf")
                if winning_pnl else None
            )
        )
    }