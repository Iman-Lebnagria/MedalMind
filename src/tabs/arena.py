"""Tab 4 - Arena & Schedule: day picker, Gantt schedule, Paris venue map, venue card.  DESIGN ONLY.

Same contract as the other tabs: build_tab(athletes, medals) -> (update_fn, outputs).
This version returns no outputs, so app.py skips the wiring. When you add logic, replace the
placeholder figures with px.timeline / the venue map, return the components in `outputs`,
and fill them in update_fn (the global Sport filter should drive the Gantt).
"""
from html import escape

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

NAVY, LAND, INK = "#0A0A0C", "#141418", "#F3EEDF"
DAYS = ["All days"] + [f"{d} Jul" for d in range(26, 32)] + [f"{d} Aug" for d in range(1, 12)]

CSS = """<style>
.mm-arena,.mm-arena *{color:#F3EEDF !important}
.mm-arena .muted{color:#B8B0A0 !important}
.mm-arena{border-radius:16px;padding:20px;
 background:linear-gradient(160deg,rgba(40,90,120,.25),rgba(15,40,70,.22));
 backdrop-filter:blur(18px) saturate(1.35);-webkit-backdrop-filter:blur(18px) saturate(1.35);
 border:1px solid rgba(140,200,230,.30);
 box-shadow:0 8px 28px rgba(0,0,0,.22),inset 0 1px 0 rgba(180,220,255,.18)}
.mm-arena .kick{font-size:12px;letter-spacing:.14em;text-transform:uppercase}
.mm-arena h3{font:700 24px Georgia,serif;margin:4px 0 8px}
.mm-arena .tag{display:inline-block;padding:3px 10px;border-radius:12px;background:rgba(242,184,75,.25);font-size:12px;font-weight:600;margin:4px 6px 0 0}
.mm-arena .row{display:flex;justify-content:space-between;padding:8px 0;border-top:1px solid rgba(140,200,230,.20);font-size:14px}
.mm-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;margin-top:12px}
.mm-legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
</style>"""

def venue_card_html(v: dict | None = None) -> str:
    """Venue spotlight card. Pass name / address / capacity / sports, or leave empty for the placeholder."""
    v = v or {}
    name = escape(str(v.get("name", "Venue name")))
    sports = "".join(f'<span class="tag">{escape(s)}</span>' for s in v.get("sports", ["Sport"]))
    row = lambda k, val: f'<div class="row"><span class="muted">{k}</span><b>{escape(str(val))}</b></div>'
    legend = "".join(f'<span><i style="background:{c}"></i>{t}</span>' for t, c in
                     [("Stadium", "#F2B84B"), ("Arena", "#D4B896"), ("Outdoor", "#7FD1AE"), ("Aquatic", "#4C9FD8")])
    return (f'{CSS}<div class="mm-arena"><div class="kick muted">📍 Venue spotlight</div><h3>{name}</h3>{sports}'
            f'<div style="margin-top:12px;">{row("Address", v.get("address", "—"))}{row("Capacity", v.get("capacity", "—"))}'
            f'{row("Events", v.get("events", "—"))}</div><div class="mm-legend">{legend}</div></div>')


def _skeleton_gantt(height: int = 460) -> go.Figure:
    """Faint 'skeleton' bars so the layout reads as a schedule before real data is wired in."""
    fig = go.Figure()
    for i, (start, length) in enumerate([(0, 5), (2, 6), (1, 4), (4, 7), (3, 5), (6, 4), (2, 3)]):
        fig.add_trace(go.Bar(y=[f"Sport {i + 1}"], x=[length], base=[start], orientation="h",
                             marker=dict(color="#4A4030"), hoverinfo="skip", showlegend=False))
    fig.add_annotation(text="✨ Schedule timeline (Gantt) appears here", showarrow=False,
                       font=dict(size=16, color=INK), bgcolor=LAND, borderpad=8)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed")
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      title=dict(text="Event schedule", x=0.02, font=dict(size=20, family="Georgia, serif")),
                      font=dict(color=INK), margin=dict(l=20, r=20, t=60, b=20), bargap=0.4)
    return fig


def _placeholder_map(height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text="✨ Paris venue map appears here", showarrow=False, font=dict(size=16, color=INK))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      title=dict(text="Venues of Paris 2024", x=0.02, font=dict(size=20, family="Georgia, serif")),
                      font=dict(color=INK), margin=dict(l=20, r=20, t=60, b=20))
    return fig


def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):
    """Call inside `with gr.Tab(...)`. Design only: returns no outputs to wire."""
    gr.Radio(DAYS, value="All days", label="📅 Day of the Games")
    with gr.Row():
        with gr.Column(scale=3):
            gr.Plot(_skeleton_gantt(), show_label=False)
        with gr.Column(scale=2):
            gr.Plot(_placeholder_map(), show_label=False)
            gr.HTML(venue_card_html())

    def update(nocs, sports, medal_types):
        return []

    return update, []