"""Tab 5 - AI Predictor: athlete form, verdict card with threshold gauge, explanation, feedback.
DESIGN ONLY (no model yet).

Same contract as the other tabs: build_tab(athletes, medals) -> (update_fn, outputs).
This version returns no outputs, so app.py skips the wiring. When you add logic:
  - give the form components names, wire `predict_btn.click(fn, [age, gender, ...], [result, shap_plot, sentence])`,
  - call result_card_html(verdict, probability, threshold) with the real values,
  - wire the two feedback buttons to the logging function.
"""
from html import escape

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

NAVY, INK = "#0A0A0C", "#F3EEDF"

CSS = """<style>
.mm-res{border-radius:16px;padding:20px;
 background:linear-gradient(160deg,rgba(40,90,120,.28),rgba(20,50,80,.20) 50%,rgba(15,35,60,.30));
 backdrop-filter:blur(18px) saturate(1.35);-webkit-backdrop-filter:blur(18px) saturate(1.35);
 border:1px solid rgba(140,200,230,.30);
 box-shadow:0 8px 28px rgba(0,0,0,.22),inset 0 1px 0 rgba(180,220,255,.18)}
.mm-res,.mm-res *{color:#F3EEDF !important}
.mm-res .muted{color:#B8B0A0 !important}
.mm-res .kick{font-size:12px;letter-spacing:.14em;text-transform:uppercase}
.mm-res .verdict{font:800 34px/1.1 Georgia,serif;margin:6px 0 4px}
.mm-res .track{position:relative;height:16px;border-radius:8px;background:rgba(10,30,50,.45);margin:18px 0 8px}
.mm-res .fill{height:16px;border-radius:8px;background:linear-gradient(90deg,#8A7040,#F2B84B)}
.mm-res .thr{position:absolute;top:-6px;width:3px;height:28px;border-radius:2px;background:#FFFFFF}
.mm-res .scale{display:flex;justify-content:space-between;font-size:12px}
</style>"""


def result_card_html(verdict: str = "Medal not likely", probability: float = 0.31,
                     threshold: float = 0.35, example: bool = True) -> str:
    """Prediction card: verdict, probability gauge with the decision threshold marked."""
    badge = "Example output" if example else "Prediction"
    icon = "🥇" if probability >= threshold else "🎯"
    return (f'{CSS}<div class="mm-res"><div class="kick muted">{badge}</div>'
            f'<div class="verdict">{icon} {escape(verdict)}</div>'
            f'<div class="muted">Confidence (probability of a medal): <b>{probability:.2f}</b></div>'
            f'<div class="track"><div class="fill" style="width:{probability * 100:.0f}%"></div>'
            f'<div class="thr" style="left:{threshold * 100:.0f}%"></div></div>'
            f'<div class="scale muted"><span>0</span><span>threshold {threshold:.2f}</span><span>1</span></div></div>')


def _placeholder_figure(title: str, hint: str, height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=f"✨ {hint}", showarrow=False, font=dict(size=15, color=INK))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      font=dict(family="Inter, Segoe UI, sans-serif", color=INK),
                      title=dict(text=title, x=0.02, font=dict(size=18, family="Georgia, serif")),
                      margin=dict(l=20, r=20, t=55, b=20))
    return fig


def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):
    """Call inside `with gr.Tab(...)`. Design only: returns no outputs to wire."""
    sports = sorted(athletes["discipline"].dropna().unique())
    countries = sorted(athletes["country_code"].dropna().unique())
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🏃 Line up an athlete")
            with gr.Row():
                gr.Number(value=24, label="Age (years)")
                gr.Radio(["Female", "Male"], value="Female", label="Gender")
            with gr.Row():
                gr.Number(value=178, label="Height (cm)")
                gr.Number(value=70, label="Weight (kg)")
            with gr.Row():
                gr.Dropdown(sports, label="Sport")
                gr.Dropdown(countries, label="Country (NOC)")
            gr.Button("Predict", variant="primary", size="lg")
        with gr.Column(scale=1):
            gr.HTML(result_card_html())
            gr.Plot(_placeholder_figure("Why? Top features for this prediction",
                                        "SHAP bar chart appears here"), show_label=False)
            gr.Markdown("*The model leans mostly on the sport and the country. This shows what the model uses, "
                        "not what causes success.*")
            with gr.Row():
                gr.Button("👍 Helpful")
                gr.Button("👎 Not helpful")
            with gr.Accordion("About this model", open=False):
                gr.Markdown("Medal / no-medal classifier trained on age, height, weight, gender, sport and country. "
                            "Performance is modest, judged by F1, ROC-AUC and PR-AUC. Body stats are not destiny.")

    def update(nocs, sports, medal_types):
        return []

    return update, []