"""Tab 2 - Global & Continental: highlights banner, medal globe/map, sunburst, grouped bars.

Same pattern as overview.py:
    build_tab(athletes, medals) creates the tab's components and returns (update_fn, outputs).
    update_fn(nocs, sports, medal_types) filters with filter_data() and returns one value per output.
app.py wires the three global filters to update_fn, so one filter change refreshes every tab.

Expected columns in `medals`: country, country_code (NOC), discipline, medal, and `continent`
(added by load_data.py). If `continent` is missing, rows are grouped as "Unknown".
Look: warm beige & gold canvas, gold scale, medal-coloured rings.
"""
from html import escape

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import MEDAL_COLORS, MEDAL_ORDER
from src.data.filters import filter_data

NO_DATA = "No data for this selection"
UNKNOWN = "Unknown"

# --- look & feel -------------------------------------------------------------------------------
NAVY, LAND, OCEAN, GRID, INK = "rgba(0,0,0,0)", "rgba(20,50,80,0.35)", "rgba(30,80,120,0.25)", "rgba(140,200,230,0.25)", "#F3EEDF"
SCALE = [[0, "#1A1A22"], [0.25, "#3A3428"], [0.55, "#A89060"], [0.8, "#F2B84B"], [1, "#FFE08A"]]
CONTINENT_COLORS = ["#F2B84B", "#4C9FD8", "#E08A3C", "#2F8F83", "#D4B896", "#C9A86C", "#7FD1AE"]
BAN_CSS = "<style>.mm-ban,.mm-ban *{color:#F3EEDF !important}</style>"   # beats Gradio's text colour
MEDAL_ICONS = {m: icon for m, icon in zip(MEDAL_ORDER, ["🥇", "🥈", "🥉"])}

# Olympic (NOC) codes that differ from ISO-3 codes, which plotly's maps need.
NOC_TO_ISO3 = {
    "GER": "DEU", "NED": "NLD", "SUI": "CHE", "GRE": "GRC", "DEN": "DNK", "POR": "PRT",
    "CRO": "HRV", "BUL": "BGR", "SLO": "SVN", "LAT": "LVA", "RSA": "ZAF", "CHI": "CHL",
    "ZIM": "ZWE", "INA": "IDN", "IRI": "IRN", "KSA": "SAU", "UAE": "ARE", "TPE": "TWN",
    "MAS": "MYS", "PHI": "PHL", "VIE": "VNM", "MGL": "MNG", "NGR": "NGA", "ALG": "DZA",
    "BAH": "BHS", "BAR": "BRB", "ISV": "VIR", "CAY": "CYM", "BER": "BMU", "ANT": "ATG",
    "SKN": "KNA", "VIN": "VCT", "GRN": "GRD", "SEY": "SYC", "MRI": "MUS", "KUW": "KWT",
    "OMA": "OMN", "BRN": "BHR", "TAN": "TZA", "ZAM": "ZMB", "MAD": "MDG", "NEP": "NPL",
    "BAN": "BGD", "SRI": "LKA", "FIJ": "FJI", "SAM": "WSM", "TGA": "TON", "ESA": "SLV",
    "GUA": "GTM", "HON": "HND", "CRC": "CRI", "PAR": "PRY", "NCA": "NIC", "HAI": "HTI",
    "LBA": "LBY", "CGO": "COG", "CHA": "TCD", "GAM": "GMB", "MTN": "MRT", "BUR": "BFA",
    "CAM": "KHM", "MYA": "MMR", "BRU": "BRN", "PUR": "PRI", "KOS": "XKX",
}


def _style(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        font=dict(family="Inter, Segoe UI, sans-serif", color=INK),
        title=dict(text=title, x=0.02, font=dict(size=20, family="Georgia, serif")),
        margin=dict(l=20, r=20, t=60, b=20), legend_title_text="",
        hoverlabel=dict(bgcolor="rgba(20,50,80,0.85)", bordercolor="#F2B84B", font_size=13),
        transition=dict(duration=500, easing="cubic-in-out"))
    try:                                   # rounded bars need a recent plotly; skip on older ones
        fig.update_layout(barcornerradius=8)
    except ValueError:
        pass
    return fig


def _empty_figure(message: str = NO_DATA, height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=f"🏟️  {message}", showarrow=False, font=dict(size=18, color=INK))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, "", height)


def prepare(medals: pd.DataFrame) -> pd.DataFrame:
    """Add the helper columns this tab needs (iso3, continent) and fill gaps, once at startup."""
    m = medals.copy()
    if "continent" not in m.columns:
        m["continent"] = UNKNOWN
    for col in ("continent", "country", "discipline"):
        m[col] = m[col].fillna(UNKNOWN)
    m["iso3"] = m["country_code"].map(NOC_TO_ISO3).fillna(m["country_code"])
    return m


def _counts(medals_f: pd.DataFrame, by) -> pd.DataFrame:
    """Medal counts per group, one column per medal type in MEDAL_ORDER."""
    keys = list(by) if isinstance(by, (list, tuple)) else [by]
    return (medals_f.groupby(keys + ["medal"]).size()
            .unstack(fill_value=0).reindex(columns=MEDAL_ORDER, fill_value=0))


# --- highlights banner ---------------------------------------------------------------------------
def highlights_html(medals_f: pd.DataFrame) -> str:
    box = ("flex:1;min-width:200px;padding:14px 16px;border-radius:12px;"
           "background:rgba(255,255,255,.12);backdrop-filter:blur(4px);")
    wrap = ("display:flex;gap:12px;flex-wrap:wrap;padding:16px;border-radius:16px;color:#F3EEDF;"
            "background:linear-gradient(160deg,rgba(40,90,120,.25) 0%,rgba(20,50,80,.18) 50%,rgba(15,35,60,.28) 100%);"
            "backdrop-filter:blur(18px) saturate(1.35);-webkit-backdrop-filter:blur(18px) saturate(1.35);"
            "border:1px solid rgba(140,200,230,.28);"
            "box-shadow:0 8px 28px rgba(0,0,0,.22),inset 0 1px 0 rgba(180,220,255,.18);")
    if medals_f.empty:
        return f'{BAN_CSS}<div class="mm-ban" style="{wrap}"><div style="{box}">🏟️ {NO_DATA}</div></div>'

    by_country = _counts(medals_f, "country").sort_values(MEDAL_ORDER, ascending=False)
    top = by_country.iloc[0]
    sport = medals_f["discipline"].value_counts()
    continent = medals_f["continent"].value_counts()

    def card(icon, label, name, detail):
        return (f'<div style="{box}"><div style="font-size:12px;letter-spacing:.1em;'
                f'text-transform:uppercase;opacity:.8;">{icon} {label}</div>'
                f'<div style="font-size:22px;font-weight:700;margin:4px 0;">{escape(str(name))}</div>'
                f'<div style="font-size:13px;opacity:.85;">{detail}</div></div>')

    golds = " ".join(f"{MEDAL_ICONS[m]} {int(top[m])}" for m in MEDAL_ORDER)
    return (f'{BAN_CSS}<div class="mm-ban" style="{wrap}">'
            + card("🏆", "Leading nation", by_country.index[0], golds)
            + card("🏅", "Most medalled sport", sport.index[0], f"{sport.iloc[0]:,} medals")
            + card("🌍", "Leading continent", continent.index[0], f"{continent.iloc[0]:,} medals")
            + "</div>")


# --- charts --------------------------------------------------------------------------------------
def medal_map(medals_f: pd.DataFrame) -> go.Figure:
    """Glowing medal map: beige-to-gold countries, gold bubbles for gold medals, Globe/Flat switch."""
    if medals_f.empty:
        return _empty_figure(height=520)
    counts = _counts(medals_f, ["iso3", "country"])
    counts["Total"] = counts.sum(axis=1)
    df = counts.reset_index()
    gold = df[MEDAL_ORDER[0]]

    fig = go.Figure()
    fig.add_trace(go.Choropleth(
        locations=df["iso3"], z=df["Total"], text=df["country"], colorscale=SCALE,
        customdata=df[MEDAL_ORDER].values, marker_line_color=INK, marker_line_width=0.4,
        colorbar=dict(title="Medals", thickness=12, len=0.6),
        hovertemplate=("<b>%{text}</b><br>🥇 %{customdata[0]}   🥈 %{customdata[1]}   "
                       "🥉 %{customdata[2]}<br>Total: <b>%{z}</b><extra></extra>")))
    shown = df[gold > 0]
    fig.add_trace(go.Scattergeo(
        locations=shown["iso3"], locationmode="ISO-3", hoverinfo="skip", name="Gold medals",
        marker=dict(size=6 + 3.5 * shown[MEDAL_ORDER[0]] ** 0.5, color=MEDAL_COLORS[MEDAL_ORDER[0]],
                    opacity=0.85, line=dict(color="#FFFFFF", width=1))))
    fig.update_geos(
        projection_type="orthographic", projection_rotation=dict(lon=10, lat=25),
        showocean=True, oceancolor="rgba(30,90,130,0.35)", showland=True, landcolor="rgba(20,45,70,0.40)",
        showcountries=True, countrycolor="rgba(140,200,230,0.30)", showcoastlines=False, showframe=False,
        bgcolor="rgba(0,0,0,0)", showlakes=False)
    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="right", x=0.02, y=0.02,
        bgcolor="rgba(20,50,80,0.75)", font=dict(color=INK),
        buttons=[dict(label="🌍 Globe", method="relayout", args=[{"geo.projection.type": "orthographic"}]),
                 dict(label="🗺️ Flat map", method="relayout", args=[{"geo.projection.type": "natural earth"}])])],
        showlegend=False, margin=dict(l=0, r=0, t=60, b=0))
    return _style(fig, "Where the medals went (drag the globe to spin it)", 520)


def medal_sunburst(medals_f: pd.DataFrame) -> go.Figure:
    """Continent > Country > Sport > Medal, outer ring painted in real medal colours. Click to zoom."""
    if medals_f.empty:
        return _empty_figure(height=560)
    data = (medals_f.groupby(["continent", "country", "discipline", "medal"]).size()
            .reset_index(name="count"))
    names = sorted(data["continent"].unique())
    cmap = {c: CONTINENT_COLORS[i % len(CONTINENT_COLORS)] for i, c in enumerate(names)}
    cmap[UNKNOWN] = "#5A5040"
    fig = px.sunburst(data, path=["continent", "country", "discipline", "medal"], values="count",
                      color="continent", color_discrete_map=cmap)
    trace = fig.data[0]
    colors = list(trace.marker.colors)
    for i, label in enumerate(trace.labels):          # leaf ring: gold / silver / bronze
        if label in MEDAL_COLORS:
            colors[i] = MEDAL_COLORS[label]
    trace.marker.colors = colors
    fig.update_traces(insidetextorientation="radial", marker_line=dict(color=NAVY, width=1),
                      hovertemplate="<b>%{label}</b><br>%{value} medals<br>%{percentParent:.0%} of %{parent}<extra></extra>")
    return _style(fig, "Continent → Country → Sport → Medal (click a slice to zoom)", 560)


def grouped_bars(medals_f: pd.DataFrame, by: str, title: str, top: int | None = None,
                 horizontal: bool = False) -> go.Figure:
    """Side-by-side Gold / Silver / Bronze bars per group, with value labels."""
    if medals_f.empty:
        return _empty_figure(height=560)
    counts = _counts(medals_f, by)
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    if top:
        counts = counts.head(top)
    long = counts.reset_index().melt(id_vars=by, var_name="medal", value_name="count")
    axes = dict(y=by, x="count", orientation="h") if horizontal else dict(x=by, y="count")
    fig = px.bar(long, color="medal", barmode="group", color_discrete_map=MEDAL_COLORS,
                 category_orders={by: list(counts.index), "medal": MEDAL_ORDER},
                 labels={"count": "Medals", by: ""}, **axes)
    fig.update_traces(texttemplate="%{x}" if horizontal else "%{y}", textposition="outside",
                      cliponaxis=False, marker_line=dict(color=NAVY, width=1),
                      hovertemplate="<b>%{" + ("y" if horizontal else "x") + "}</b><br>%{fullData.name}: <b>%{"
                                    + ("x" if horizontal else "y") + "}</b><extra></extra>")
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    return _style(fig, title, 560)      # same height as the sunburst beside it


def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):
    """Call inside `with gr.Tab(...)`. Returns (update_fn, outputs) for app.py to wire to the filters."""
    medals = prepare(medals)
    banner = gr.HTML(elem_classes=["mm-water"])
    world = gr.Plot(show_label=False, elem_classes=["mm-water"])
    with gr.Row():
        sunburst = gr.Plot(show_label=False, elem_classes=["mm-water"])
        by_continent = gr.Plot(show_label=False, elem_classes=["mm-water"])
    by_sport = gr.Plot(show_label=False, elem_classes=["mm-water"])

    def update(nocs, sports, medal_types):
        m = filter_data(medals, nocs, sports, medal_types)
        return (highlights_html(m),
                medal_map(m),
                medal_sunburst(m),
                grouped_bars(m, "continent", "Medals by continent"),
                grouped_bars(m, "discipline", "Top 10 sports by medals", top=10, horizontal=True))

    return update, [banner, world, sunburst, by_continent, by_sport]