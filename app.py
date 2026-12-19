"""MedalMind - Paris 2024 Olympics dashboard. Thin assembler: filters + tabs only, no chart code here.

Run:  python app.py
To add a tab: write src/tabs/<name>.py with build_tab(athletes, medals) -> (update_fn, outputs),
then add one `with gr.Tab(...)` block below and append its result to `tabs`.
Look: "Paris at night" - hero header, navy canvas, lane-style tabs (CSS + HERO below).
"""
import base64
import io
from pathlib import Path

import gradio as gr
from PIL import Image

from src.config import MEDAL_ORDER
from src.data.load_data import load_processed
from src.tabs import ai_predictor, arena, global_analysis, overview
from src.tabs import athletes as athletes_tab

athletes, medals = load_processed()
athletes = athletes[athletes["is_competitor"]]          # real competitors only (no alternates)

country_choices = sorted(
    {(f"{row.country} ({row.country_code})", row.country_code)
     for row in athletes[["country", "country_code"]].drop_duplicates().itertuples()})
sport_choices = sorted(set(athletes["discipline"].dropna()) | set(medals["discipline"].dropna()))

def _wallpaper_data_uri(rel_path: str = "assets/wallpaper.jpg", max_width: int = 1920) -> str:
    """Read assets/wallpaper.jpg, shrink it for the web and embed it as a data URI (empty if missing)."""
    path = Path(__file__).parent / rel_path
    if not path.exists():
        return ""
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_width, max_width))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=75, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


WALL = _wallpaper_data_uri()

# Gradio's colour variables are overridden on the container, so this works in light and dark mode.
CSS = """
<style>
body{background:#05070F !important}
.gradio-container{
 --body-background-fill:#0B1230;--background-fill-primary:#141C3F;--background-fill-secondary:#0F1738;
 --block-background-fill:rgba(20,28,63,.82);--block-border-color:rgba(242,184,75,.25);--border-color-primary:#26305F;
 --body-text-color:#F3EEDF;--body-text-color-subdued:#B5BBD3;--block-label-text-color:#B5BBD3;
 --block-title-text-color:#B5BBD3;--input-background-fill:#1C2650;--input-border-color:#33407A;
 --color-accent:#B7A2F0;--color-accent-soft:#2B2F77;--checkbox-label-background-fill:#1C2650;
 --checkbox-label-background-fill-hover:#26305F;--checkbox-label-text-color:#F3EEDF;
 --checkbox-background-color:#1C2650;--checkbox-background-color-selected:#B7A2F0;
 --checkbox-border-color:#5B3FA3;--panel-background-fill:#141C3F;
 background:linear-gradient(rgba(0,0,0,.62),rgba(0,0,0,.78)),url("@@WALL@@") center top/cover fixed,#05070F !important;color:#F3EEDF}
.mm-hero{position:relative;overflow:hidden;border-radius:18px;padding:28px 28px 48px;margin-bottom:12px;
 min-height:460px;display:flex;flex-direction:column;justify-content:flex-end;
 border:1px solid rgba(242,184,75,.45);box-shadow:0 10px 40px rgba(0,0,0,.45),0 0 0 1px rgba(255,255,255,.04) inset;
 background:linear-gradient(90deg,rgba(0,0,0,.72) 0%,rgba(0,0,0,.35) 38%,rgba(0,0,0,0) 66%),
  linear-gradient(180deg,rgba(0,0,0,0) 62%,rgba(0,0,0,.55) 100%),
  url("@@WALL@@") center 16%/cover,#000}
.mm-hero svg.tower,.mm-hero .sun{display:none}            /* the photo already has the tower and the rings */
.mm-hero h1{text-shadow:0 2px 20px rgba(0,0,0,.8),0 2px 6px rgba(0,0,0,.7)}
.mm-hero .kick{text-shadow:0 1px 6px rgba(0,0,0,.7)}
.mm-hero,.mm-hero *{color:#F3EEDF !important}
.mm-hero .kick{color:#E8CF7A !important;font-size:14px !important;letter-spacing:.14em;text-transform:uppercase;font-weight:600}
.mm-hero h1{font-family:Georgia,serif !important;font-weight:800 !important;font-size:clamp(42px,6vw,68px) !important;line-height:1.05 !important;margin:8px 0 10px !important;border:0 !important}
.mm-hero p{margin:0;max-width:540px;opacity:.95;font-size:17px !important;line-height:1.5 !important}
.mm-hero svg.tower{position:absolute;right:40px;bottom:-4px;height:250px;fill:#0B1230;opacity:.95}
.mm-hero .sun{position:absolute;right:20px;bottom:10px;width:230px;height:230px;border-radius:50%;
 background:radial-gradient(circle,rgba(242,214,122,.9) 0%,rgba(242,214,122,0) 70%)}
.mm-hero svg.seine{position:absolute;left:0;bottom:0;width:100%;height:26px}
@media (max-width:700px){.mm-hero svg.tower,.mm-hero .sun{display:none}}
.mm-filters{position:relative;z-index:50;border:1px solid rgba(242,184,75,.35);border-radius:14px;padding:8px;background:rgba(20,28,63,.7);backdrop-filter:blur(8px)}
button[role="tab"]{color:#B5BBD3 !important;font-weight:600 !important;border-radius:12px 12px 0 0 !important}
button[role="tab"][aria-selected="true"]{background:#5B3FA3 !important;color:#FFFFFF !important;
 border-bottom:3px solid #F2B84B !important}
.tab-container,.tab-wrapper,div[role="tablist"]{border-color:#5B3FA3 !important}
/* shooting stars: thin streaks that cross the page every few seconds, never block clicks */
.mm-sky{position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:5}
.mm-sky i{position:absolute;top:-12%;left:var(--x);width:2px;height:110px;border-radius:2px;opacity:0;
 background:linear-gradient(180deg,rgba(255,255,255,0),#FFE9A8 75%,#FFFFFF);
 filter:drop-shadow(0 0 6px rgba(255,233,168,.9));transform:rotate(35deg);
 animation:mm-fall var(--d) linear var(--t) infinite}
@keyframes mm-fall{0%{opacity:0;transform:translate(0,0) rotate(35deg)}
 3%{opacity:1}12%{opacity:0;transform:translate(-460px,640px) rotate(35deg)}
 100%{opacity:0;transform:translate(-460px,640px) rotate(35deg)}}
.mm-hero .tw{position:absolute;width:3px;height:3px;border-radius:50%;background:#FFF6D6;
 animation:mm-twinkle 2.6s ease-in-out infinite}
@keyframes mm-twinkle{0%,100%{opacity:.15;transform:scale(.6)}50%{opacity:1;transform:scale(1.4)}}
@media (prefers-reduced-motion:reduce){.mm-sky,.mm-hero .tw{display:none}}
</style>
"""


HERO = """
<div class="mm-hero"><div class="sun"></div>@@TW@@
 <div class="kick">Paris · 26 July – 11 August 2024</div>
 <h1>MedalMind</h1>
 <p>Explore the Paris Games by country, sport and athlete, then ask a model who is likely to reach the podium.</p>
 <svg class="tower" viewBox="0 0 200 300" role="img" aria-label="Eiffel Tower silhouette"><path d="M100 4L103 56L111 108L124 168L148 296H124L112 252Q100 226 88 252L76 296H52L76 168L89 108L97 56Z"/><rect x="82" y="104" width="36" height="7" rx="2"/><rect x="68" y="164" width="64" height="8" rx="2"/></svg>
 <svg class="seine" viewBox="0 0 1200 26" preserveAspectRatio="none" aria-hidden="true"><path d="M0 10Q75 0 150 10T300 10T450 10T600 10T750 10T900 10T1050 10T1200 10V26H0Z" fill="#2A4B8D"/><path d="M0 18Q75 10 150 18T300 18T450 18T600 18T750 18T900 18T1050 18T1200 18V26H0Z" fill="#14213D" opacity=".75"/></svg>
</div>
"""

# seven shooting stars: left position, cycle length (s), start delay (s)
SKY = '<div class="mm-sky" aria-hidden="true">' + "".join(
    f'<i style="--x:{x}%;--d:{d}s;--t:{t}s"></i>'
    for x, d, t in [(35, 9, 0), (55, 11, 2.5), (72, 8, 5), (88, 12, 1), (100, 10, 6.5), (45, 13, 8), (65, 9.5, 4)]
) + "</div>"
TWINKLES = "".join(f'<b class="tw" style="top:{t}%;left:{l}%;animation-delay:{d}s"></b>'
                   for t, l, d in [(10, 6, 0), (22, 18, .8), (12, 31, 1.6), (30, 44, .4), (8, 55, 2),
                                   (26, 63, 1.2), (14, 74, .2), (34, 82, 1.9), (9, 90, .6), (40, 12, 2.2)])

with gr.Blocks(title="MedalMind - Paris 2024") as demo:
    gr.HTML(CSS.replace("@@WALL@@", WALL) + SKY + HERO.replace("@@TW@@", TWINKLES))

    with gr.Row(elem_classes="mm-filters") as filter_bar:
        nocs = gr.Dropdown(country_choices, multiselect=True, label="Country (empty = all)")
        sports = gr.Dropdown(sport_choices, multiselect=True, label="Sport (empty = all)")
        medal_types = gr.CheckboxGroup(MEDAL_ORDER, value=MEDAL_ORDER, label="Medal type")
    filters = [nocs, sports, medal_types]

    tabs = []                                            # (update_fn, outputs) of every tab
    with gr.Tab("1 · Overview") as t1:
        tabs.append(overview.build_tab(athletes, medals))
    with gr.Tab("2 · Global & Continental") as t2:
        tabs.append(global_analysis.build_tab(athletes, medals))
    with gr.Tab("3 · Athletes") as t3:
        tabs.append(athletes_tab.build_tab(athletes, medals))
    with gr.Tab("4 · Arena & Schedule") as t4:
        tabs.append(arena.build_tab(athletes, medals))
    with gr.Tab("5 · AI Predictor") as t5:
        tabs.append(ai_predictor.build_tab(athletes, medals))

    # the filters drive Tabs 1-4 only; the AI tab has its own form, so hide the filter bar there
    for t in (t1, t2, t3, t4):
        t.select(lambda: gr.Row(visible=True), None, filter_bar)
    t5.select(lambda: gr.Row(visible=False), None, filter_bar)

    # every filter change refreshes every tab; also fill the tabs when the page opens
    for update_fn, outputs in tabs:
        if not outputs:                                  # design-only tabs have nothing to refresh yet
            continue
        demo.load(update_fn, filters, outputs)
        for f in filters:
            f.change(update_fn, filters, outputs)

if __name__ == "__main__":
    demo.launch()