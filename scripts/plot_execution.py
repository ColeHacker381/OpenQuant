from pathlib import Path
from zoneinfo import ZoneInfo

from openquant.market import NQ, BarInterval

from openquant.strategy import iter_market_snapshots


NEW_YORK = ZoneInfo("America/New_York")


def plot_trade(
    history,
    trade,
    destination
):

    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    from matplotlib.patches import Rectangle

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    bars = tuple(
        snapshot.latest_bar

        for snapshot in iter_market_snapshots(
            history,
            BarInterval.MINUTE_1
        )
    )

    if not bars:

        raise ValueError(
            "Cannot plot empty market history"
        )

    position = trade.position

    if (
        position.request.market_symbol
        != history.market_symbol
    ):

        raise ValueError(
            "Trade contract differs from chart contract"
        )

    def price(ticks):

        # NQ and MNQ both use quarter-point ticks.
        return ticks / 4

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    candle_width = 42 / 86400

    for bar in bars:

        x = mdates.date2num(bar.timestamp)

        opening = price(bar.open_ticks)

        closing = price(bar.close_ticks)

        high = price(bar.high_ticks)

        low = price(bar.low_ticks)

        color = (
            "#16836a"

            if closing >= opening

            else "#b34b4b"
        )

        ax.vlines(
            x,
            low,
            high,

            color=color,

            linewidth=1
        )

        body = Rectangle(
            (
                x - candle_width / 2,

                min(opening, closing)
            ),

            candle_width,

            max(
                abs(closing - opening),
                0.05
            ),

            facecolor=color,

            edgecolor=color
        )

        ax.add_patch(body)

    fair_price = history.fair_price_at(
        history.window.end
    )

    entry = price(
        position.entry_price_ticks
    )

    stop = price(
        position.stop_price_ticks
    )

    target = price(
        position.target_price_ticks
    )

    exit_price = price(
        trade.exit.price_ticks
    )

    entry_time = position.entry.bar_timestamp

    exit_time = trade.exit.bar_timestamp

    submitted_at = position.request.submitted_at

    if fair_price is not None:

        ax.axhline(
            price(fair_price),

            linestyle="--",

            color="#c58a21",

            label="Window fair price"
        )

    for level, label, color in (
        (entry, "Entry", "#3264a8"),
        (stop, "Stop", "#b34b4b"),
        (target, "Target", "#16836a")
    ):

        ax.axhline(
            level,

            color=color,

            linestyle=":",

            label=f"{label}: {level:,.2f}"
        )

    ax.axvline(
        submitted_at,

        linestyle="--",

        color="gray",

        label="Order submitted"
    )

    ax.axvspan(
        entry_time,

        trade.exit.available_at,

        color="#648ab0",

        alpha=0.08,

        label="Modeled position interval"
    )

    ax.scatter(
        entry_time,
        entry,

        marker=(
            "^"

            if position.direction.sign > 0

            else "v"
        ),

        color="#3264a8",

        s=80,

        zorder=5,

        label="Entry fill"
    )

    ax.scatter(
        exit_time,
        exit_price,

        marker="X",

        color=(
            "#16836a"

            if trade.net_pnl_cents > 0

            else "#b34b4b"
        ),

        s=80,

        zorder=5,

        label="Exit fill"
    )

    ax.autoscale_view()

    ax.set_xlim(
        history.window.start,

        history.window.end
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%H:%M",

            tz=NEW_YORK
        )
    )

    ax.set_title(
        f"OpenQuant | {history.window.trading_date}"
        f" | {history.window.name.upper()}"
        f" | {history.market_symbol}"
        f" | {position.direction.value.upper()}"
    )

    ax.set_ylabel("NQ price (points)")

    ax.set_xlabel("Time (Eastern)")

    ax.grid(
        alpha=0.15
    )

    summary = (
        f"Contracts: {position.quantity} MNQ"
        f" | Exit: {trade.exit_reason.value}"
        f" | Gross: ${trade.gross_pnl_cents / 100:,.2f}"
        f" | Fees: ${trade.commission_cents / 100:,.2f}"
        f" | Net: ${trade.net_pnl_cents / 100:,.2f}"
    )

    fig.text(
        0.5,
        0.035,

        summary,

        ha="center",

        fontsize=10
    )

    ax.legend(
        loc="best",

        fontsize=9
    )

    fig.tight_layout(
        rect=(0, 0.07, 1, 1)
    )

    fig.savefig(
        destination,

        dpi=160
    )

    plt.close(fig)