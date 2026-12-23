
"""Tab 4 - Arena & Schedule: Gantt timeline and Paris 2024 venue map."""

import ast
from html import escape
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

NAVY, LAND, INK = "#0A0A0C", "#141418", "#F3EEDF"

CSS = """<style>
.mm-arena,.mm-arena *{color:#F3EEDF !important}
.mm-arena .muted{color:#B8B0A0 !important}
.mm-arena{border-radius:16px;padding:20px;
 background:linear-gradient(160deg,rgba(40,90,120,.25),rgba(15,40,70,.22));
 backdrop-filter:blur(18px) saturate(1.35);
 border:1px solid rgba(140,200,230,.30);
 box-shadow:0 8px 28px rgba(0,0,0,.22),inset 0 1px 0 rgba(180,220,255,.18)}
.mm-arena .kick{font-size:12px;letter-spacing:.14em;text-transform:uppercase}
.mm-arena h3{font:700 24px Georgia,serif;margin:4px 0 8px}
.mm-arena .tag{display:inline-block;padding:3px 10px;border-radius:12px;
 background:rgba(242,184,75,.25);font-size:12px;font-weight:600;margin:4px 6px 0 0}
.mm-arena .row{display:flex;justify-content:space-between;padding:8px 0;
 border-top:1px solid rgba(140,200,230,.20);font-size:14px}
.mm-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;margin-top:12px}
.mm-legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
</style>"""


# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

def _load_data():
    """Load schedules, venues and fallback venue coordinates."""

    schedules = pd.read_csv(RAW_DIR / "schedules.csv")
    venues = pd.read_csv(RAW_DIR / "venues.csv")
    coordinates = pd.read_csv(
        PROCESSED_DIR / "venue_coordinates.csv"
    )

    return schedules, venues, coordinates


def _parse_sports(value):
    """Convert the sports column from text to a Python list."""

    if isinstance(value, list):
        return value

    if not isinstance(value, str):
        return []

    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, list) else []
    except (ValueError, SyntaxError):
        return []


# Load once when the tab module is initialized.
SCHEDULES, VENUES, COORDINATES = _load_data()


# ---------------------------------------------------------
# 2. PREPARE THE SCHEDULE
# ---------------------------------------------------------

def _prepare_schedule():
    """Clean dates and prepare the schedule for the Gantt chart."""

    df = SCHEDULES.copy()

    df["start_date"] = pd.to_datetime(
        df["start_date"], errors="coerce", utc=True
    ).dt.tz_convert(None)

    df["end_date"] = pd.to_datetime(
        df["end_date"], errors="coerce", utc=True
    ).dt.tz_convert(None)

    df = df.dropna(subset=["start_date", "end_date", "discipline"])

    df["day"] = df["day"].astype(str)

    return df


SCHEDULE_DATA = _prepare_schedule()

DAYS = ["All days"] + sorted(
    SCHEDULE_DATA["day"].dropna().unique().tolist()
)


# ---------------------------------------------------------
# 3. GANTT CHART
# ---------------------------------------------------------

def _gantt_figure(
    sports=None,
    selected_day="All days",
    height=560
):
    """Create the Gantt chart using Plotly Express timeline."""

    df = SCHEDULE_DATA.copy()

    # Apply the global sport filter.
    if sports:
        df = df[df["discipline"].isin(sports)]

    # Apply the local day filter.
    if selected_day and selected_day != "All days":
        df = df[df["day"] == selected_day]

    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No events available for the selected filters.",
            showarrow=False,
            font=dict(size=16, color=INK)
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=height
        )
        return fig

    fig = px.timeline(
        df,
        x_start="start_date",
        x_end="end_date",
        y="discipline",
        color="discipline",
        hover_name="event",
        hover_data={
            "phase": True,
            "venue": True,
            "status": True,
            "start_date": True,
            "end_date": True,
            "discipline": False
        },
        color_discrete_sequence=px.colors.qualitative.Bold,
        title="Paris 2024 — Competition Schedule"
    )

    fig.update_yaxes(
        autorange="reversed",
        title="Sport"
    )

    fig.update_xaxes(
        title="Date and time",
        showgrid=True,
        gridcolor="rgba(255,255,255,0.12)"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK),
        height=height,
        margin=dict(l=20, r=20, t=60, b=30),
        legend_title_text="Sport",
        bargap=0.25
    )

    return fig


# ---------------------------------------------------------
# 4. PREPARE VENUE MAP
# ---------------------------------------------------------

def _prepare_venues():
    """Combine venue information, event counts and fallback coordinates."""

    coords = COORDINATES.copy()

    coords["latitude"] = pd.to_numeric(
        coords["latitude"], errors="coerce"
    )
    coords["longitude"] = pd.to_numeric(
        coords["longitude"], errors="coerce"
    )

    coords = coords.dropna(subset=["latitude", "longitude"])

    # Count scheduled events for each venue.
    event_counts = (
        SCHEDULE_DATA.groupby("venue")
        .size()
        .reset_index(name="events")
    )

    # Match schedule venue names with the fallback coordinates.
    result = coords.merge(
        event_counts,
        left_on="venue_schedule",
        right_on="venue",
        how="left"
    )

    result["events"] = result["events"].fillna(0).astype(int)

    # Add official venue information when a match exists.
    venue_info = VENUES.copy()
    venue_info["sports_list"] = venue_info["sports"].apply(_parse_sports)

    result = result.merge(
        venue_info[["venue", "sports_list", "tag"]],
        left_on="venue_official",
        right_on="venue",
        how="left"
    )

    result["sports_list"] = result["sports_list"].apply(
        lambda x: x if isinstance(x, list) else []
    )

    return result


VENUE_DATA = _prepare_venues()


# ---------------------------------------------------------
# 5. OPENSTREETMAP VENUE MAP
# ---------------------------------------------------------

def _venue_map(height=430):
    """Create an interactive map using the free OpenStreetMap style."""

    df = VENUE_DATA.copy()

    if df.empty:
        return go.Figure()

    df["marker_size"] = df["events"].clip(lower=1)

    center = {
        "lat": float(df["latitude"].mean()),
        "lon": float(df["longitude"].mean())
    }

    fig = px.scatter_mapbox(
        df,
        lat="latitude",
        lon="longitude",
        hover_name="venue_schedule",
        hover_data={
            "venue_official": True,
            "events": True,
            "latitude": False,
            "longitude": False
        },
        size="marker_size",
        size_max=18,
        zoom=4.5,
        center=center,
        color_discrete_sequence=["#F2B84B"],
        title="Paris 2024 — Olympic Venues"
    )

    # Free OpenStreetMap tiles: no API token required.
    fig.update_layout(
        mapbox_style="open-street-map",
        mapbox=dict(
            center=center,
            zoom=4.5
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK),
        height=height,
        margin=dict(l=10, r=10, t=60, b=10)
    )

    return fig


# ---------------------------------------------------------
# 6. VENUE DETAILS CARD
# ---------------------------------------------------------

def venue_card_html(v=None):
    """Display information about a selected Olympic venue."""

    v = v or {}

    name = escape(str(v.get("name", "Venue name")))
    sports = v.get("sports", [])

    if isinstance(sports, str):
        sports = _parse_sports(sports)

    sports_html = "".join(
        f'<span class="tag">{escape(str(s))}</span>'
        for s in sports
    )

    def row(label, value):
        return (
            f'<div class="row">'
            f'<span class="muted">{escape(str(label))}</span>'
            f'<b>{escape(str(value))}</b></div>'
        )

    return (
        f'{CSS}<div class="mm-arena">'
        f'<div class="kick muted">📍 Venue spotlight</div>'
        f'<h3>{name}</h3>'
        f'{sports_html}'
        f'<div style="margin-top:12px;">'
        f'{row("Official venue", v.get("official", "—"))}'
        f'{row("Scheduled events", v.get("events", "—"))}'
        f'{row("Latitude", v.get("latitude", "—"))}'
        f'{row("Longitude", v.get("longitude", "—"))}'
        f'</div></div>'
    )


def _get_venue_card(venue_name):
    """Find a venue and return its HTML card."""

    selected = VENUE_DATA[
        VENUE_DATA["venue_schedule"] == venue_name
    ]

    if selected.empty:
        return venue_card_html()

    v = selected.iloc[0]

    return venue_card_html({
        "name": v["venue_schedule"],
        "official": v["venue_official"],
        "sports": v["sports_list"],
        "events": v["events"],
        "latitude": round(v["latitude"], 5),
        "longitude": round(v["longitude"], 5)
    })


# ---------------------------------------------------------
# 7. GRADIO TAB
# ---------------------------------------------------------

def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):
    """Build Tab 4 and return (update_fn, outputs)."""

    day_picker = gr.Dropdown(
        choices=DAYS,
        value="All days",
        label="📅 Day of the Games"
    )

    venue_choices = VENUE_DATA["venue_schedule"].dropna().tolist()

    venue_picker = gr.Dropdown(
        choices=venue_choices,
        label="📍 Select an Olympic venue",
        value=venue_choices[0] if venue_choices else None
    )

    # Keep the current global sport filter for the local day selector.
    sport_state = gr.State({"sports": None})

    with gr.Row():
        with gr.Column(scale=3):
            gantt_plot = gr.Plot(
                _gantt_figure(),
                show_label=False
            )

        with gr.Column(scale=2):
            map_plot = gr.Plot(
                _venue_map(),
                show_label=False
            )

            venue_card = gr.HTML(
                _get_venue_card(venue_choices[0])
                if venue_choices else venue_card_html()
            )

    # Called by app.py whenever a global filter changes.
    def update(nocs, sports, medal_types):
        current_sports = sports if sports else None

        gantt = _gantt_figure(
            sports=current_sports,
            selected_day="All days"
        )

        map_figure = _venue_map()

        card = (
            _get_venue_card(venue_choices[0])
            if venue_choices else venue_card_html()
        )

        new_state = {"sports": current_sports}

        return gantt, map_figure, card, new_state

    # Local day filter: preserve the current global sport selection.
    def update_day(selected_day, current_state):
        current_state = current_state or {}
        current_sports = current_state.get("sports")

        return _gantt_figure(
            sports=current_sports,
            selected_day=selected_day
        )

    # Local venue selection: update the venue card.
    def update_venue(selected_venue):
        return _get_venue_card(selected_venue)

    day_picker.change(
        fn=update_day,
        inputs=[day_picker, sport_state],
        outputs=[gantt_plot]
    )

    venue_picker.change(
        fn=update_venue,
        inputs=[venue_picker],
        outputs=[venue_card]
    )

    outputs = [
        gantt_plot,
        map_plot,
        venue_card,
        sport_state
    ]

    return update, outputs
