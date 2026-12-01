from datetime import timedelta

import matplotlib.dates as mdates

from ...market import BarInterval

from ...market.aggregation import aggregate_candles

from ...market.visualization import (
    NEW_YORK,
    draw_candles,
    draw_volume,
    find_visible_gaps
)


STATUS_COLORS = {
    "executed": "#2563eb",
    "plan_rejected": "#d97706",
    "entry_rejected": "#dc2626",
    "position_busy": "#64748b",
    "session_policy": "#64748b",
    "insufficient_risk": "#9333ea",
    "authorization_rejected": "#9333ea"
}


def price(ticks):
    return ticks / 4


def time_label(timestamp):
    return timestamp.astimezone(
        NEW_YORK
    ).strftime("%H:%M:%S")


def describe_record(record):

    setup = record.setup
    plan = record.plan
    trade = record.trade
    account = record.decision.account

    lines = [
        f"{time_label(setup.timestamp)} ET"
        f" | {setup.direction.value.upper()}"
        f" | {setup.regime.value.upper()}"
        f" | {setup.kind.value.upper()}",

        f"Status: {record.status.upper()}"
        f" | Signal: {price(setup.signal_price_ticks):,.2f}"
        f" | Fair: {price(setup.fair_price_ticks):,.2f}",

        f"Signed distance to fair: "
        f"{price(setup.toward_fair_ticks):+.2f} pts"
    ]

    if record.rejection is not None:
        lines.append(
            f"Rejection: {record.rejection}"
        )

    if plan is not None:

        lines.append(
            f"Planned SL/TP: "
            f"{price(plan.stop_distance_ticks):.2f}/"
            f"{price(plan.target_distance_ticks):.2f} pts"
            f" | RRR: {float(plan.reward_risk):.3f}"
            f" | Anchor: {plan.anchor.value}"
        )

    if trade is not None:

        position = trade.position

        lines.extend([
            f"Entry: {price(position.entry_price_ticks):,.2f}"
            f" | Stop: {price(position.stop_price_ticks):,.2f}"
            f" | Target: {price(position.target_price_ticks):,.2f}",

            f"Executed RRR: {float(position.reward_risk):.3f}"
            f" | Contracts: {position.quantity}"
            f" | Exit: {trade.exit_reason.value}"
            f" | Net PnL: ${trade.net_pnl_cents / 100:+,.2f}",

            f"Entry available: "
            f"{time_label(position.entry.available_at)}"
            f" | Exit available: "
            f"{time_label(trade.exit.available_at)}"
        ])

    if account is not None:

        remaining = (
            "N/A"
            if account.remaining_loss_distance_cents is None
            else f"${account.remaining_loss_distance_cents / 100:,.2f}"
        )

        lines.append(
            f"Account at signal: "
            f"${account.balance_cents / 100:,.2f} balance"
            f" | Loss distance: {remaining}"
            f" | Daily trades: {account.session_trade_count}"
        )

        return "\n".join(lines).replace("$", r"\$")


class FPTInspector:

    def __init__(
        self,
        history,
        records,
        config,
        *,
        flatten_lead_seconds=0,
        gap_threshold=10
    ):

        import matplotlib.pyplot as plt

        self.history = history
        self.config = config

        self.records = tuple(records)

        for record in self.records:

            if (
                record.setup.window != history.window.name

                or record.setup.trading_date
                != history.window.trading_date

                or record.setup.market_symbol
                != history.market_symbol
            ):
                raise ValueError(
                    "Inspection record belongs to another window"
                )

        self.flatten_lead_seconds = flatten_lead_seconds

        self.executed_only = False
        self.index = 0

        window = history.window

        segments = ((window.start, window.end),)

        self.series = aggregate_candles(
            history.bars,
            BarInterval.MINUTE_1,
            segments=segments
        )

        seconds = aggregate_candles(
            history.bars,
            BarInterval.SECOND_1,
            segments=segments
        )

        self.gaps = find_visible_gaps(
            seconds,
            segments,
            minimum_seconds=gap_threshold
        )

        self.figure, axes = plt.subplots(
            3, 1,
            figsize=(15, 9),
            gridspec_kw={
                "height_ratios": (5, 1, 2)
            },
            constrained_layout=True
        )

        self.price_ax = axes[0]
        self.volume_ax = axes[1]
        self.details_ax = axes[2]

        self.volume_ax.sharex(self.price_ax)

        self.figure.canvas.mpl_connect(
            "key_press_event",
            self.on_key
        )

        self.render()

    @property
    def visible_records(self):

        if self.executed_only:

            return tuple(
                record
                for record in self.records
                if record.trade is not None
            )

        return self.records

    @property
    def selected(self):

        records = self.visible_records

        if not records:
            return None

        return records[self.index]

    def on_key(self, event):

        if event.key == "e":

            self.executed_only = not self.executed_only

            self.index = 0

        elif event.key in ("right", "left"):

            records = self.visible_records

            if not records:
                return

            direction = 1 if event.key == "right" else -1

            self.index = (
                self.index + direction
            ) % len(records)

        elif event.key == "home":

            self.index = 0

        elif event.key == "end":

            self.index = max(
                0,
                len(self.visible_records) - 1
            )

        else:
            return

        self.render()

    def render(self):

        ax = self.price_ax
        volume = self.volume_ax
        details = self.details_ax

        ax.clear()
        volume.clear()
        details.clear()

        window = self.history.window

        start = mdates.date2num(window.start)
        end = mdates.date2num(window.end)

        draw_candles(ax, self.series)
        draw_volume(volume, self.series)

        # Continuation region.

        continuation_end = min(
            window.end,

            window.start + timedelta(
                minutes=self.config.continuation_minutes
            )
        )

        ax.axvspan(
            start,

            mdates.date2num(continuation_end),

            color="#648ab0",

            alpha=0.08,

            label="Continuation"
        )

        # Fair price starts when its opening
        # observation becomes available.

        opening = self.history.opening_bar

        limits = list(ax.get_ylim())

        if opening is not None:

            fair = price(opening.open_ticks)

            ax.hlines(
                fair,

                mdates.date2num(opening.end_timestamp),

                end,

                color="#d97706",

                linestyle="--",

                label=f"Fair price: {fair:,.2f}"
            )

            limits.append(fair)

        # Unobserved seconds are shown explicitly.

        for first, last in self.gaps:

            for axis in (ax, volume):

                axis.axvspan(
                    mdates.date2num(first),
                    mdates.date2num(last),
                    color="#d97706",
                    alpha=0.12,
                    linewidth=0
                )

        if self.flatten_lead_seconds:

            cutoff = window.end - timedelta(
                seconds=self.flatten_lead_seconds
            )

            ax.axvline(
                mdates.date2num(cutoff),
                color="#64748b",
                linestyle=":",
                label="Entry cutoff"
            )

        # Signal markers appear at decision time,
        # not at the signal candle's opening time.

        for record in self.visible_records:

            setup = record.setup

            marker = (
                "^"
                if setup.direction_sign == 1
                else "v"
            )

            if record.trade is None:
                marker = "x"

            ax.scatter(
                mdates.date2num(setup.timestamp),

                price(setup.signal_price_ticks),

                marker=marker,

                color=STATUS_COLORS.get(
                    record.status,
                    "#94a3b8"
                ),

                s=25,

                alpha=0.65,

                zorder=4
            )

        selected = self.selected

        if selected is not None:

            limits.extend(
                self.draw_selected(selected)
            )

            details.text(
                0.01,
                0.97,
                describe_record(selected),
                transform=details.transAxes,
                va="top",
                family="monospace",
                fontsize=10
            )

        else:

            details.text(
                0.01,
                0.95,
                "No matching recorded setups",
                transform=details.transAxes,
                va="top"
            )

        padding = max(
            (max(limits) - min(limits)) * 0.03,
            1.0
        )

        ax.set_ylim(
            min(limits) - padding,

            max(limits) + padding
        )

        ax.set_xlim(start, end)

        visible = self.visible_records

        selection = (
            f"{self.index + 1}/{len(visible)}"
            if visible else "0/0"
        )

        mode = (
            "Executed trades"
            if self.executed_only
            else "All recorded setups"
        )

        ax.set_title(
            f"{window.trading_date} | "
            f"{window.name.upper()} | "
            f"{self.history.market_symbol}\n"
            f"{mode}: {selection} | "
            f"Second coverage: "
            f"{self.history.coverage_ratio:.1%}"
        )

        ax.set_ylabel("NQ price")

        volume.set_xlabel("New York time")

        volume.xaxis.set_major_formatter(
            mdates.DateFormatter(
                "%H:%M",
                tz=NEW_YORK
            )
        )

        ax.tick_params(labelbottom=False)

        ax.grid(alpha=0.15)
        volume.grid(alpha=0.15)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.025),
            ncol=5,
            fontsize=8
        )

        details.axis("off")

        self.figure.suptitle(
            "OpenQuant FPT Inspector\n"
            "Left/Right: inspect | E: executed only "
            "| Home/End: first/last"
        )

        self.figure.canvas.draw_idle()

    def draw_selected(self, record):

        ax = self.price_ax

        setup = record.setup
        plan = record.plan
        trade = record.trade

        signal_x = mdates.date2num(
            setup.timestamp
        )

        signal_y = price(
            setup.signal_price_ticks
        )

        limits = [signal_y]

        ax.axvline(
            signal_x,

            color="#2563eb",

            alpha=0.45,

            linestyle=":"
        )

        ax.scatter(
            signal_x,
            signal_y,
            facecolors="none",
            edgecolors="#2563eb",
            s=140,
            linewidths=1.5,
            zorder=8,
            label="Selected signal"
        )

        # Highlight the actual signal candle.

        ax.axvspan(
            mdates.date2num(
                setup.signal_bar.timestamp
            ),

            signal_x,

            color="#2563eb",

            alpha=0.12
        )

        # Show the structural level that
        # qualified this particular setup.

        if (
            setup.structure_aligned
            and setup.structure is not None
        ):

            features = (
                setup.structure.bullish

                if setup.direction_sign == 1

                else setup.structure.bearish
            )

            if features is not None:

                level = features.level

                level_y = price(
                    level.price_ticks
                )

                ax.hlines(
                    level_y,

                    mdates.date2num(level.known_at),

                    signal_x,

                    color="#9333ea",

                    linewidth=2,

                    label="Known BOS level"
                )

                limits.append(level_y)

        if plan is not None:

            # These are hypothetical signal-price
            # levels, not necessarily actual orders.

            geometry = plan.signal_geometry

            for ticks, label in (
                (
                    geometry.stop_price_ticks,
                    "Planned SL"
                ),
                (
                    geometry.target_price_ticks,
                    "Planned TP"
                )
            ):

                value = price(ticks)

                ax.axhline(
                    value,

                    linestyle=":",

                    color="#64748b",

                    alpha=0.8,

                    label=label
                )

                limits.append(value)

        if trade is None:

            return limits

        position = trade.position

        # Mark the modeled bar times.
        # Information-availability timestamps
        # are displayed separately in the details.

        entry_x = mdates.date2num(
            position.entry.bar_timestamp
        )

        exit_x = mdates.date2num(
            trade.exit.bar_timestamp
        )

        entry_y = price(position.entry_price_ticks)

        exit_y = price(trade.exit.price_ticks)

        stop_y = price(position.stop_price_ticks)

        target_y = price(position.target_price_ticks)

        ax.scatter(
            entry_x,

            entry_y,

            marker="^" if setup.direction_sign == 1 else "v",

            color="#2563eb",

            edgecolors="white",

            s=110,

            zorder=9,

            label="Actual entry"
        )

        ax.scatter(
            exit_x,

            exit_y,

            marker="s",

            color=(
                "#16a34a"
                if trade.winning
                else "#dc2626"
            ),

            edgecolors="white",

            s=100,

            zorder=9,

            label=f"Exit: {trade.exit_reason.value}"
        )

        # Use a visible interval for same-second
        # entries and exits.

        bracket_end = max(
            exit_x,
            entry_x + 1 / 86_400
        )

        ax.hlines(
            [stop_y, target_y],

            entry_x,

            bracket_end,

            colors=["#dc2626", "#16a34a"],

            linewidths=1.5,

            linestyles="--"
        )

        ax.fill_between(
            [entry_x, bracket_end],

            [entry_y, entry_y],

            [stop_y, stop_y],

            color="#dc2626",

            alpha=0.12,

            label="Actual stop"
        )

        ax.fill_between(
            [entry_x, bracket_end],

            [entry_y, entry_y],

            [target_y, target_y],

            color="#16a34a",

            alpha=0.12,

            label="Actual target"
        )

        limits.extend([
            entry_y,
            exit_y,
            stop_y,
            target_y
        ])

        return limits