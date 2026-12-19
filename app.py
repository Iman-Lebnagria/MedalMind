"""MedalMind - Paris 2024 Olympics dashboard. Thin assembler: filters + tabs only, no chart code here.

Run:  python app.py
To add a tab: write src/tabs/<name>.py with build_tab(athletes, medals) -> (update_fn, outputs),
then add one `with gr.Tab(...)` block below and append its result to `tabs`.
"""
import gradio as gr

from src.config import MEDAL_ORDER
from src.data.load_data import load_processed
from src.tabs import overview

athletes, medals = load_processed()
athletes = athletes[athletes["is_competitor"]]          # real competitors only (no alternates)

country_choices = sorted(
    {(f"{row.country} ({row.country_code})", row.country_code)
     for row in athletes[["country", "country_code"]].drop_duplicates().itertuples()})
sport_choices = sorted(set(athletes["discipline"].dropna()) | set(medals["discipline"].dropna()))

with gr.Blocks(title="MedalMind - Paris 2024") as demo:
    gr.Markdown("# MedalMind: Paris 2024 Olympics\nAnalytics dashboard and medal prediction")

    with gr.Row():
        nocs = gr.Dropdown(country_choices, multiselect=True, label="Country (empty = all)")
        sports = gr.Dropdown(sport_choices, multiselect=True, label="Sport (empty = all)")
        medal_types = gr.CheckboxGroup(MEDAL_ORDER, value=MEDAL_ORDER, label="Medal type")
    filters = [nocs, sports, medal_types]

    tabs = []                                            # (update_fn, outputs) of every tab
    with gr.Tab("Overview"):
        tabs.append(overview.build_tab(athletes, medals))
    with gr.Tab("Global & Continental"):
        gr.Markdown("Tab 2 - coming soon (Iman)")
    with gr.Tab("Athletes"):
        gr.Markdown("Tab 3 - coming soon (Fatima)")
    with gr.Tab("Arena & Schedule"):
        gr.Markdown("Tab 4 - coming soon (Israe)")
    with gr.Tab("AI Predictor"):
        gr.Markdown("Tab 5 - coming soon (Israe)")

    # every filter change refreshes every tab; also fill the tabs when the page opens
    for update_fn, outputs in tabs:
        demo.load(update_fn, filters, outputs)
        for f in filters:
            f.change(update_fn, filters, outputs)

if __name__ == "__main__":
    demo.launch()