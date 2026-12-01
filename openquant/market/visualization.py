from dataclasses import dataclass
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates

from matplotlib.collections import (
    LineCollection,
    PolyCollection
)

from .aggregation import measure_coverage
from .dataset import SessionWindow
from .models import BarInterval


NEW_YORK = ZoneInfo("America/New_York")

BULLISH_COLOR = "#16a34a"
BEARISH_COLOR = "#dc2626"
FAIR_PRICE_COLOR = "#2563eb"
GAP_COLOR = "#d97706"


def draw_candles(ax, series):

    wicks = []
    bodies = []
    body_colors = []

    dojis = []
    doji_colors = []

    width = (
        series.interval.value
        / 86_400
        * 0.75
    )

    half_width = width / 2

    for bar in series:

        # Matplotlib dates are measured in days.
        x = mdates.date2num(bar.timestamp)

        # Center the candle inside its time bucket.
        x += series.interval.value / 86_400 / 2

        opening = bar.open_ticks / 4
        high = bar.high_ticks / 4
        low = bar.low_ticks / 4
        closing = bar.close_ticks / 4

        color = (
            BULLISH_COLOR
            if closing >= opening
            else BEARISH_COLOR
        )

        wicks.append(
            ((x, low), (x, high))
        )

        if opening == closing:

            dojis.append(
                (
                    (x - half_width, opening),
                    (x + half_width, opening)
                )
            )

            doji_colors.append(color)

        else:

            bottom = min(opening, closing)
            top = max(opening, closing)

            bodies.append([
                (x - half_width, bottom),
                (x - half_width, top),
                (x + half_width, top),
                (x + half_width, bottom)
            ])

            body_colors.append(color)

    if wicks:

        wick_colors = [
            BULLISH_COLOR
            if bar.close_ticks >= bar.open_ticks
            else BEARISH_COLOR

            for bar in series
        ]

        ax.add_collection(
            LineCollection(
                wicks,
                colors=wick_colors,
                linewidths=0.8
            )
        )

    if bodies:

        ax.add_collection(
            PolyCollection(
                bodies,
                facecolors=body_colors,
                edgecolors="none"
            )
        )

    if dojis:

        ax.add_collection(
            LineCollection(
                dojis,
                colors=doji_colors,
                linewidths=1.0
            )
        )

    if len(series):

        lowest = min(
            bar.low_ticks / 4
            for bar in series
        )

        highest = max(
            bar.high_ticks / 4
            for bar in series
        )

        padding = max(
            (highest - lowest) * 0.04,
            1.0
        )

        ax.set_ylim(
            lowest - padding,
            highest + padding
        )

def draw_volume(ax, series):

    polygons = []
    colors = []

    width = (
        series.interval.value
        / 86_400
        * 0.75
    )

    half_width = width / 2

    for bar in series:

        x = mdates.date2num(bar.timestamp)

        x += series.interval.value / 86_400 / 2

        polygons.append([
            (x - half_width, 0),
            (x - half_width, bar.volume),
            (x + half_width, bar.volume),
            (x + half_width, 0)
        ])

        colors.append(
            BULLISH_COLOR
            if bar.close_ticks >= bar.open_ticks
            else BEARISH_COLOR
        )

    if polygons:

        ax.add_collection(
            PolyCollection(
                polygons,
                facecolors=colors,
                edgecolors="none",
                alpha=0.65
            )
        )

    maximum = max(
        (bar.volume for bar in series),
        default=0
    )

    ax.set_ylim(
        0,
        max(1, maximum * 1.1)
    )

    ax.set_ylabel("Volume")

def find_visible_gaps(
    series,
    segments,
    *,
    minimum_seconds=10
):

    if (
        series.interval
        is not BarInterval.SECOND_1
    ):
        raise ValueError(
            "Gap detection requires one-second candles"
        )

    if (
        type(minimum_seconds) is not int
        or minimum_seconds < 1
    ):
        raise ValueError(
            "Minimum gap must be a positive integer"
        )

    gaps = []

    for start, end in segments:

        cursor = start

        for bar in series:

            if not start <= bar.timestamp < end:
                continue

            duration = (
                bar.timestamp - cursor
            ).total_seconds()

            if duration >= minimum_seconds:

                gaps.append(
                    (cursor, bar.timestamp)
                )

            cursor = bar.end_timestamp

        duration = (
            end - cursor
        ).total_seconds()

        if duration >= minimum_seconds:

            gaps.append((cursor, end))

    return tuple(gaps)

def render_session(
    price_ax,
    volume_ax,
    session,
    *,
    interval=BarInterval.MINUTE_1,
    window=SessionWindow.RESEARCH,
    gap_threshold=10
):

    price_ax.clear()
    volume_ax.clear()

    segments = session.window_segments(window)

    if not segments:
        raise ValueError("Empty session window")

    seconds = session.history(
        BarInterval.SECOND_1,
        window=window
    )

    series = session.history(
        interval,
        window=window
    )

    coverage = measure_coverage(
        seconds,
        segments=segments
    )

    draw_candles(price_ax, series)
    draw_volume(volume_ax, series)

    start = segments[0][0]
    end = segments[-1][1]

    # Do not display a fair-price reference in the
    # premarket before that reference is available.

    reference_available = (
        session.research_start
        + BarInterval.SECOND_1.duration
    )

    reference = session.fair_price_at(end)

    if (
        reference is not None
        and end > reference_available
    ):

        price_ax.hlines(
            float(reference),

            xmin=mdates.date2num(
                max(start, reference_available)
            ),

            xmax=mdates.date2num(end),

            colors=FAIR_PRICE_COLOR,

            linestyles="dashed",

            linewidth=1.2,

            label=f"Fair price: {float(reference):,.2f}"
        )

    late_start = datetime.combine(
        session.trading_date,
        time(11, 0),
        tzinfo=NEW_YORK
    )

    if start <= late_start < end:

        price_ax.axvline(
            mdates.date2num(late_start),
            color="#64748b",
            linestyle="--",
            linewidth=0.9,
            label="11:00 ET"
        )

    gaps = find_visible_gaps(
        seconds,
        segments,
        minimum_seconds=gap_threshold
    )

    for gap_start, gap_end in gaps:

        for ax in (price_ax, volume_ax):

            ax.axvspan(
                mdates.date2num(gap_start),
                mdates.date2num(gap_end),

                color=GAP_COLOR,

                alpha=0.18,

                linewidth=0
            )

    title = (
        f"{session.trading_date} | "
        f"{session.symbol} | "
        f"{interval.name} | "
        f"{window.value}"
    )

    if session.rollover:

        title += " | ROLLOVER"

    price_ax.set_title(title)

    price_ax.set_ylabel("NQ price")

    volume_ax.set_xlabel("New York time")

    for ax in (price_ax, volume_ax):

        ax.grid(alpha=0.15)

        ax.set_xlim(
            mdates.date2num(start),
            mdates.date2num(end)
        )

    locator = mdates.AutoDateLocator(
        tz=NEW_YORK,
        minticks=4,
        maxticks=9
    )

    volume_ax.xaxis.set_major_locator(locator)

    volume_ax.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%m-%d %H:%M:%S",
            tz=NEW_YORK
        )
    )

    price_ax.tick_params(
        axis="x",
        labelbottom=False
    )

    if not len(series):

        price_ax.text(
            0.5,
            0.5,
            "No complete candles in this window",

            transform=price_ax.transAxes,

            ha="center",
            va="center"
        )

    handles, labels = (
        price_ax.get_legend_handles_labels()
    )

    if handles:

        price_ax.legend(
            handles,
            labels,
            loc="upper left"
        )

    return coverage

INTERVALS = (
    BarInterval.SECOND_1,
    BarInterval.MINUTE_1,
    BarInterval.MINUTE_5,
    BarInterval.MINUTE_15,
    BarInterval.HOUR_1
)


WINDOWS = (
    SessionWindow.RESEARCH,
    SessionWindow.PREMARKET,
    SessionWindow.FULL_SESSION
)


@dataclass
class ExplorerState:

    dates: tuple[date, ...]

    position: int = 0

    interval: BarInterval = BarInterval.MINUTE_1

    window: SessionWindow = SessionWindow.RESEARCH

    def __post_init__(self):

        if not self.dates:
            raise ValueError("No available sessions")

        if any(
            type(value) is not date
            for value in self.dates
        ):
            raise TypeError("Expected trading dates")

        if self.dates != tuple(
            sorted(set(self.dates))
        ):
            raise ValueError(
                "Dates must be unique and chronological"
            )

        if not 0 <= self.position < len(self.dates):
            raise ValueError("Invalid session position")

        if not isinstance(self.interval, BarInterval):
            raise TypeError("Invalid interval")

        if not isinstance(self.window, SessionWindow):
            raise TypeError("Invalid window")

    @property
    def trading_date(self):

        return self.dates[self.position]

    def move(self, offset):

        self.position = max(
            0,

            min(
                len(self.dates) - 1,
                self.position + offset
            )
        )

    def cycle_interval(self):

        index = INTERVALS.index(self.interval)

        self.interval = INTERVALS[
            (index + 1) % len(INTERVALS)
        ]

    def cycle_window(self):

        index = WINDOWS.index(self.window)

        self.window = WINDOWS[
            (index + 1) % len(WINDOWS)
        ]

class MarketExplorer:

    def __init__(
        self,
        dataset,
        state,
        *,
        gap_threshold=10
    ):

        import matplotlib.pyplot as plt

        from matplotlib.widgets import Button

        self.dataset = dataset
        self.state = state
        self.gap_threshold = gap_threshold

        self.figure, axes = plt.subplots(
            2,
            1,

            sharex=True,

            figsize=(14, 8),

            gridspec_kw={
                "height_ratios": [4, 1]
            }
        )

        self.price_ax, self.volume_ax = axes

        self.figure.subplots_adjust(
            left=0.08,
            right=0.97,
            top=0.91,
            bottom=0.19,
            hspace=0.08
        )

        self.status = self.figure.text(
            0.5,
            0.025,
            "",
            ha="center",
            fontsize=9
        )

        self.buttons = {}

        definitions = (
            ("previous", "Previous", self.previous),
            ("next", "Next", self.next),
            ("interval", "Interval", self.change_interval),
            ("window", "Window", self.change_window),
            ("reset", "Reset zoom", self.reset_zoom)
        )

        for index, definition in enumerate(
            definitions
        ):

            name, label, callback = definition

            button_ax = self.figure.add_axes([
                0.08 + index * 0.18,
                0.065,
                0.15,
                0.045
            ])

            button = Button(
                button_ax,
                label
            )

            button.on_clicked(callback)

            self.buttons[name] = button

        self.figure.canvas.mpl_connect(
            "key_press_event",
            self.on_key
        )

        self.figure.canvas.mpl_connect(
            "scroll_event",
            self.on_scroll
        )

        self.redraw()

    def redraw(self):

        session = self.dataset.get_session(
            self.state.trading_date
        )

        coverage = render_session(
            self.price_ax,
            self.volume_ax,
            session,

            interval=self.state.interval,

            window=self.state.window,

            gap_threshold=self.gap_threshold
        )

        self.full_xlim = (
            self.price_ax.get_xlim()
        )

        ratio = coverage.coverage_ratio

        percentage = (
            f"{ratio:.2%}"
            if ratio is not None
            else "N/A"
        )

        longest = (
            coverage.longest_gap.missing_seconds

            if coverage.longest_gap is not None

            else 0
        )

        self.status.set_text(
            f"Session {self.state.position + 1}"
            f"/{len(self.state.dates)}"
            f" | Coverage: {percentage}"
            f" | Observed seconds: "
            f"{coverage.observed_seconds:,}"
            f" | Longest gap: {longest}s"
        )

        self.buttons["interval"].label.set_text(
            self.state.interval.name
        )

        self.buttons["window"].label.set_text(
            self.state.window.value
        )

        # Clear stale toolbar navigation history
        # after switching to a different chart.

        toolbar = self.figure.canvas.toolbar

        if toolbar is not None:
            toolbar.update()

        self.figure.canvas.draw_idle()

    def previous(self, event=None):

        self.state.move(-1)
        self.redraw()

    def next(self, event=None):

        self.state.move(1)
        self.redraw()

    def change_interval(self, event=None):

        self.state.cycle_interval()
        self.redraw()

    def change_window(self, event=None):

        self.state.cycle_window()
        self.redraw()

    def reset_zoom(self, event=None):

        self.redraw()

    def on_key(self, event):

        if event.key == "[":

            self.previous()

        elif event.key == "]":

            self.next()

        elif event.key in (
            "1", "2", "3", "4", "5"
        ):

            self.state.interval = INTERVALS[
                int(event.key) - 1
            ]

            self.redraw()

        elif event.key == "w":

            self.change_window()

        elif event.key == "r":

            self.reset_zoom()

    def on_scroll(self, event):

        if event.inaxes not in (
            self.price_ax,
            self.volume_ax
        ):
            return

        if event.xdata is None:
            return

        if event.button not in ("up", "down"):
            return

        left, right = self.price_ax.get_xlim()

        full_left, full_right = self.full_xlim

        current_width = right - left

        full_width = full_right - full_left

        if current_width <= 0:
            return

        factor = (
            0.8
            if event.button == "up"
            else 1.25
        )

        # Allow zoom down to approximately
        # five displayed candle intervals.

        minimum_width = min(
            full_width,

            5 * self.state.interval.value
            / 86_400
        )

        new_width = max(
            minimum_width,

            min(
                full_width,
                current_width * factor
            )
        )

        anchor = (
            (event.xdata - left)
            / current_width
        )

        anchor = max(
            0.0,
            min(1.0, anchor)
        )

        new_left = (
            event.xdata
            - anchor * new_width
        )

        new_left = max(
            full_left,

            min(
                full_right - new_width,
                new_left
            )
        )

        new_right = new_left + new_width

        self.price_ax.set_xlim(
            new_left,
            new_right
        )

        self.figure.canvas.draw_idle()

