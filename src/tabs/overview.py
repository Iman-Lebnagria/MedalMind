"""Tab 1 - Overview: scoreboard KPIs, medal podium, medal donut, Top 10 medal race.

Pattern every tab follows (copy it for Tabs 2-5):
    build_tab(athletes, medals) creates the tab's components and returns (update_fn, outputs).
    update_fn(nocs, sports, medal_types) filters with filter_data() and returns one value per output.
app.py wires the three global filters to update_fn, so one filter change refreshes every tab.
Look: "Paris at night" - same palette as global_analysis.py.
"""
from html import escape

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from src.config import MEDAL_COLORS, MEDAL_ORDER
from src.data.filters import filter_data

NO_DATA = "No data for this selection"

NAVY, LAND, GRID, INK, GOLD = "#0A0A0C", "#141418", "#2A2A30", "#F3EEDF", "#F2B84B"
POD_CSS = ("<style>.pod,.pod *{color:#F3EEDF !important}"
           ".pod .blk,.pod .blk *{color:#0A0A0C !important}</style>")   # beats Gradio's text colour
MEDAL_ICONS = dict(zip(MEDAL_ORDER, ["🥇", "🥈", "🥉"]))
KPI_ICONS = {"Athletes": "🏃", "Countries": "🌍", "Sports": "🏅", "Medals": "🥇", "Events": "📅"}


def _style(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        font=dict(family="Inter, Segoe UI, sans-serif", color=INK),
        title=dict(text=title, x=0.02, font=dict(size=20, family="Georgia, serif")),
        margin=dict(l=20, r=30, t=60, b=20), legend_title_text="",
        hoverlabel=dict(bgcolor="rgba(20,50,80,0.85)", bordercolor=GOLD, font_size=13),
        transition=dict(duration=500, easing="cubic-in-out"))
    try:                                   # rounded bars need a recent plotly; skip on older ones
        fig.update_layout(barcornerradius=8)
    except ValueError:
        pass
    return fig


def _empty_figure(message: str = NO_DATA, height: int = 420) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=f"🏟️  {message}", showarrow=False, font=dict(size=18, color=INK))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, "", height)


def compute_kpis(athletes_f: pd.DataFrame, medals_f: pd.DataFrame) -> dict:
    return {
        "Athletes": athletes_f["code"].nunique(),
        "Countries": athletes_f["country_code"].nunique(),
        "Sports": athletes_f["discipline"].nunique(),
        "Medals": len(medals_f),
        "Events": len(medals_f[["discipline", "event"]].drop_duplicates()),
    }


def kpi_cards_html(kpis: dict) -> str:
    """Scoreboard cards that pop in one after another."""
    style = ("<style>@keyframes pop{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}"
             "@media (prefers-reduced-motion:reduce){.kpi{animation:none!important}}"
             ".kpi,.kpi *{color:#F3EEDF !important}.kpi .val{color:#FFE08A !important}</style>")
    card = ("flex:1;min-width:140px;padding:16px 10px;text-align:center;border-radius:14px;color:#F3EEDF;"
            "background:linear-gradient(160deg,rgba(40,90,120,.28),rgba(15,40,70,.22));"
            "backdrop-filter:blur(16px) saturate(1.3);-webkit-backdrop-filter:blur(16px) saturate(1.3);"
            "border:1px solid rgba(140,200,230,.30);border-bottom:3px solid #F2B84B;"
            "box-shadow:0 6px 20px rgba(0,0,0,.2),inset 0 1px 0 rgba(180,220,255,.2);"
            "animation:pop .6s ease both;animation-delay:{delay}s;")
    cards = "".join(
        f'<div class="kpi" style="{card.format(delay=round(i * 0.08, 2))}">'
        f'<div style="font-size:22px;">{KPI_ICONS.get(label, "")}</div>'
        f'<div class="val" style="font:700 32px \'Courier New\',monospace;color:#FFE08A;letter-spacing:.06em;">{value:,}</div>'
        f'<div style="font-size:12px;letter-spacing:.12em;text-transform:uppercase;opacity:.8;">{label}</div></div>'
        for i, (label, value) in enumerate(kpis.items()))
    return f'{style}<div style="display:flex;gap:12px;flex-wrap:wrap;">{cards}</div>'


def _ranking(medals_f: pd.DataFrame) -> pd.DataFrame:
    """Medal counts per country in official order: most golds, then silvers, then bronzes."""
    counts = (medals_f.groupby(["country", "medal"]).size().unstack(fill_value=0)
              .reindex(columns=MEDAL_ORDER, fill_value=0))
    return counts.sort_values(MEDAL_ORDER, ascending=False)


def podium_html(medals_f: pd.DataFrame) -> str:
    """Top 3 nations on a podium (2nd - 1st - 3rd), blocks in gold / silver / bronze."""
    wrap = ("height:420px;box-sizing:border-box;display:flex;flex-direction:column;"   # same height as the donut
            "padding:16px;border-radius:16px;color:#F3EEDF;"
            "background:linear-gradient(160deg,rgba(40,90,120,.25) 0%,rgba(20,50,80,.18) 50%,rgba(15,35,60,.28) 100%);"
            "backdrop-filter:blur(18px) saturate(1.35);-webkit-backdrop-filter:blur(18px) saturate(1.35);"
            "border:1px solid rgba(140,200,230,.28);"
            "box-shadow:0 8px 28px rgba(0,0,0,.22),inset 0 1px 0 rgba(180,220,255,.18);")
    if medals_f.empty:
        return f'{POD_CSS}<div class="pod" style="{wrap}justify-content:center;text-align:center;">🏟️ {NO_DATA}</div>'
    top = _ranking(medals_f).head(3)
    heights = [240, 180, 130]
    cols = []
    for rank, (country, row) in enumerate(top.iterrows()):
        medal = MEDAL_ORDER[rank]
        block = (f'<div style="flex:1;max-width:150px;text-align:center;">'
                 f'<div style="font-size:30px;">{MEDAL_ICONS[medal]}</div>'
                 f'<div style="font-weight:700;margin:2px 0;">{escape(str(country))}</div>'
                 f'<div class="blk" style="height:{heights[rank]}px;border-radius:10px 10px 0 0;padding-top:8px;'
                 f'background:{MEDAL_COLORS[medal]};color:#1A1610;font:800 26px Georgia,serif;">'
                 f'{int(row.sum())}<div style="font:600 11px Inter,sans-serif;">medals</div></div></div>')
        cols.append(block)
    order = [1, 0, 2] if len(cols) == 3 else list(range(len(cols)))   # 2nd - 1st - 3rd
    inner = "".join(cols[i] for i in order)
    return (f'{POD_CSS}<div class="pod" style="{wrap}"><div style="font:700 20px Georgia,serif;margin-bottom:12px;">The podium</div>'
            f'<div style="flex:1;display:flex;align-items:flex-end;justify-content:center;gap:8px;">{inner}</div></div>')


def medal_donut(medals_f: pd.DataFrame) -> go.Figure:
    counts = medals_f["medal"].value_counts().reindex(MEDAL_ORDER, fill_value=0)
    if counts.sum() == 0:
        return _empty_figure()
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values, hole=0.62, sort=False, pull=[0.06, 0, 0],
        marker=dict(colors=[MEDAL_COLORS[m] for m in counts.index], line=dict(color=NAVY, width=3)),
        textinfo="percent", textfont=dict(color="#1A1610", size=14),
        hovertemplate="<b>%{label}</b><br>%{value} medals (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{int(counts.sum()):,}</b><br>medals", showarrow=False,
                       font=dict(size=22, color=INK))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05))
    return _style(fig, "Medal distribution")


def top10_standings(medals_f: pd.DataFrame) -> go.Figure:
    """Horizontal 'medal race': stacked gold / silver / bronze bars with the total at the end."""
    if medals_f.empty:
        return _empty_figure()
    top = _ranking(medals_f).head(10)
    fig = go.Figure()
    for medal in MEDAL_ORDER:
        fig.add_trace(go.Bar(
            y=top.index, x=top[medal], name=medal, orientation="h",
            marker=dict(color=MEDAL_COLORS[medal], line=dict(color=NAVY, width=1)),
            hovertemplate="<b>%{y}</b><br>" + MEDAL_ICONS[medal] + " %{x}<extra></extra>"))
    totals = top.sum(axis=1)
    fig.add_trace(go.Scatter(x=totals, y=top.index, mode="text", text=[f"<b>{t}</b>" for t in totals],
                             textposition="middle right", showlegend=False, hoverinfo="skip",
                             textfont=dict(color=INK, size=13)))
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.08))
    fig.update_yaxes(autorange="reversed", gridcolor=GRID)
    fig.update_xaxes(gridcolor=GRID, title="Medals")
    return _style(fig, "Top 10 medal standings", 480)


def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):
    """Call inside `with gr.Tab(...)`. Returns (update_fn, outputs) for app.py to wire to the filters."""
    kpis_html = gr.HTML(elem_classes=["mm-water"])
    with gr.Row():
        podium = gr.HTML(elem_classes=["mm-water"])
        donut = gr.Plot(show_label=False, elem_classes=["mm-water"])
    top10 = gr.Plot(show_label=False, elem_classes=["mm-water"])

    def update(nocs, sports, medal_types):
        a = filter_data(athletes, nocs, sports, medal_types)
        m = filter_data(medals, nocs, sports, medal_types)
        return kpi_cards_html(compute_kpis(a, m)), podium_html(m), medal_donut(m), top10_standings(m)

    return update, [kpis_html, podium, donut, top10]