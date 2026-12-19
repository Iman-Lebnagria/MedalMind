"""Tab 1 - Overview: KPI cards, medal donut, Top 10 medal standings.

Pattern every tab follows (copy it for Tabs 2-5):
    build_tab(athletes, medals) creates the tab's components and returns (update_fn, outputs).
    update_fn(nocs, sports, medal_types) filters with filter_data() and returns one value per output.
app.py wires the three global filters to update_fn, so one filter change refreshes every tab.
"""
import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import MEDAL_COLORS, MEDAL_ORDER
from src.data.filters import filter_data

NO_DATA = "No data for this selection"


def _empty_figure(message: str = NO_DATA) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=16))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(template="plotly_white", height=380)
    return fig


def compute_kpis(athletes_f: pd.DataFrame, medals_f: pd.DataFrame) -> dict:
    return {
        "Athletes": athletes_f["code"].nunique(),
        "Countries": athletes_f["country_code"].nunique(),
        "Sports": athletes_f["discipline"].nunique(),
        "Medals": len(medals_f),
        "Events": len(medals_f[["discipline", "event"]].drop_duplicates()),
    }


def kpi_cards_html(kpis: dict) -> str:
    card = ("flex:1;min-width:130px;padding:14px 10px;text-align:center;border-radius:10px;"
            "border:1px solid var(--border-color-primary,#d0d0d0);background:var(--block-background-fill,#fff);")
    cards = "".join(
        f'<div style="{card}"><div style="font-size:28px;font-weight:700;">{value:,}</div>'
        f'<div style="font-size:13px;opacity:.7;">{label}</div></div>'
        for label, value in kpis.items())
    return f'<div style="display:flex;gap:12px;flex-wrap:wrap;">{cards}</div>'


def medal_donut(medals_f: pd.DataFrame) -> go.Figure:
    counts = medals_f["medal"].value_counts().reindex(MEDAL_ORDER, fill_value=0)
    if counts.sum() == 0:
        return _empty_figure()
    fig = px.pie(names=counts.index, values=counts.values, hole=0.55,
                 color=counts.index, color_discrete_map=MEDAL_COLORS, title="Medal distribution")
    fig.update_traces(textinfo="label+value+percent", sort=False)
    fig.update_layout(template="plotly_white", height=380, showlegend=False)
    return fig


def top10_standings(medals_f: pd.DataFrame) -> go.Figure:
    if medals_f.empty:
        return _empty_figure()
    counts = (medals_f.groupby(["country", "medal"]).size().unstack(fill_value=0)
              .reindex(columns=MEDAL_ORDER, fill_value=0))
    # official order: most golds, then silvers, then bronzes
    top = counts.sort_values(MEDAL_ORDER, ascending=False).head(10)
    long = top.reset_index().melt(id_vars="country", var_name="medal", value_name="count")
    fig = px.bar(long, x="country", y="count", color="medal", color_discrete_map=MEDAL_COLORS,
                 category_orders={"country": list(top.index), "medal": MEDAL_ORDER},
                 title="Top 10 medal standings", labels={"count": "Medals", "country": ""})
    fig.update_layout(template="plotly_white", height=380, legend_title_text="")
    return fig


def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):
    """Call inside `with gr.Tab(...)`. Returns (update_fn, outputs) for app.py to wire to the filters."""
    kpis_html = gr.HTML()
    with gr.Row():
        donut = gr.Plot(label="Medal distribution")
        top10 = gr.Plot(label="Top 10 medal standings")

    def update(nocs, sports, medal_types):
        a = filter_data(athletes, nocs, sports, medal_types)
        m = filter_data(medals, nocs, sports, medal_types)
        return kpi_cards_html(compute_kpis(a, m)), medal_donut(m), top10_standings(m)

    return update, [kpis_html, donut, top10]