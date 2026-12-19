"""Tab 3 - Athletes: search + profile card, gender split, age violin.  DESIGN ONLY (no logic yet).

Same contract as the other tabs: build_tab(athletes, medals) -> (update_fn, outputs).
This version returns no outputs, so app.py skips the wiring. When you add logic:
  1. put the real values into profile_card_html({...}) and the plots,
  2. create gr.HTML / gr.Plot components, return them in `outputs`, and fill them in update_fn.
"""
from html import escape

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

NAVY, INK = "#0A0A0C", "#F3EEDF"

CARD_CSS = """<style>
.mm-prof{border-radius:16px;padding:20px;
 background:linear-gradient(160deg,rgba(40,90,120,.25),rgba(15,40,70,.22));
 backdrop-filter:blur(18px) saturate(1.35);-webkit-backdrop-filter:blur(18px) saturate(1.35);
 border:1px solid rgba(140,200,230,.30);
 box-shadow:0 8px 28px rgba(0,0,0,.22),inset 0 1px 0 rgba(180,220,255,.18)}
.mm-prof,.mm-prof *{color:#F3EEDF !important}
.mm-prof .muted{color:#B8B0A0 !important}
.mm-prof .top{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.mm-prof .ava{width:96px;height:96px;border-radius:50%;padding:4px;flex:none;
 background:conic-gradient(#C9A227,#A8AFB8,#B0702F,#C9A227)}
.mm-prof .ava div{width:100%;height:100%;border-radius:50%;background:rgba(15,30,50,.6);display:grid;place-items:center;font-size:40px}
.mm-prof h3{font:700 26px Georgia,serif;margin:0}
.mm-prof .tag{display:inline-block;padding:3px 10px;border-radius:12px;background:rgba(242,184,75,.25);font-size:12px;font-weight:600;margin:6px 6px 0 0}
.mm-prof .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;margin-top:16px}
.mm-prof .tile{background:rgba(180,220,255,.08);border-radius:10px;padding:10px 12px}
.mm-prof .tile b{display:block;font-size:18px}
.mm-prof .tile span{font-size:11px;letter-spacing:.1em;text-transform:uppercase}
</style>"""
PLACEHOLDER = {"name": "Athlete name", "noc": "NOC", "sport": "Sport", "age": "—", "height": "— cm",
               "weight": "— kg", "coach": "—", "disciplines": "—", "gold": "–", "silver": "–", "bronze": "–"}


def profile_card_html(p: dict | None = None) -> str:
    """Athlete profile card. Pass a dict with the keys of PLACEHOLDER; missing keys show a placeholder."""
    v = {k: escape(str(({**PLACEHOLDER, **(p or {})})[k])) for k in PLACEHOLDER}
    tile = lambda label, value: f'<div class="tile"><span class="muted">{label}</span><b>{value}</b></div>'
    return (f'{CARD_CSS}<div class="mm-prof"><div class="top"><div class="ava"><div>🏃</div></div>'
            f'<div><h3>{v["name"]}</h3><span class="tag">{v["noc"]}</span><span class="tag">{v["sport"]}</span></div></div>'
            f'<div class="grid">{tile("Age", v["age"])}{tile("Height", v["height"])}{tile("Weight", v["weight"])}'
            f'{tile("Coach", v["coach"])}{tile("Disciplines", v["disciplines"])}</div>'
            f'<div class="grid">{tile("🥇 Gold", v["gold"])}{tile("🥈 Silver", v["silver"])}{tile("🥉 Bronze", v["bronze"])}</div>'
            f'<div class="muted" style="font-size:12px;margin-top:12px;">The profile photo appears when the data has an image link.</div></div>')


def _placeholder_figure(title: str, hint: str, height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=f"✨ {hint}", showarrow=False, font=dict(size=16, color=INK))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      font=dict(family="Inter, Segoe UI, sans-serif", color=INK),
                      title=dict(text=title, x=0.02, font=dict(size=20, family="Georgia, serif")),
                      margin=dict(l=20, r=20, t=60, b=20))
    return fig


def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):
    """Call inside `with gr.Tab(...)`. Design only: returns no outputs to wire."""
    with gr.Row():
        with gr.Column(scale=1):
            gr.Dropdown(choices=[], label="🔎 Search an athlete", info="Type a name to see the profile card")
            gr.HTML(profile_card_html())
        with gr.Column(scale=1):
            gr.Plot(_placeholder_figure("Gender distribution", "Donut chart of women and men appears here", 460),
                    show_label=False)
    gr.Plot(_placeholder_figure("Age distribution by sport", "Violin / box plots of athlete ages appear here"),
            show_label=False)

    def update(nocs, sports, medal_types):
        return []

    return update, []