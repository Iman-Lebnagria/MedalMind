"""MedalMind - Paris 2024 Olympics dashboard. Thin assembler: filters + tabs only, no chart code here.

Run:  python app.py
To add a tab: write src/tabs/<name>.py with build_tab(athletes, medals) -> (update_fn, outputs),
then add one `with gr.Tab(...)` block below and append its result to `tabs`.
Look: "Paris at night" - the photo behind everything, dark water-glass panels, gold accents (CSS + HERO below).
"""
import base64
import io
from pathlib import Path
import os
import gradio as gr
from PIL import Image

from src.config import MEDAL_COLORS, MEDAL_ORDER
from src.data.load_data import load_processed
from src.tabs import ai_predictor, arena, global_analysis, overview
from src.tabs import athletes as athletes_tab

# light medal colours: every tab shares this dictionary, so they all change from here
MEDAL_COLORS.update(zip(MEDAL_ORDER, ["#FFF0B3", "#CDE8FF", "#FFCBA8"]))


athletes, medals = load_processed()
athletes = athletes[athletes["is_competitor"]]          # real competitors only (no alternates)

country_choices = sorted(
    {(f"{row.country} ({row.country_code})", row.country_code)
     for row in athletes[["country", "country_code"]].drop_duplicates().itertuples()})
sport_choices = sorted(set(athletes["discipline"].dropna()) | set(medals["discipline"].dropna()))


def _wallpaper(rel_path: str = "assets/wallpaper5.png", max_width: int = 2560) -> tuple[str, str]:
    """Read the banner image, encode it for the web. Returns (CSS url(...) value, width/height ratio)."""
    path = Path(__file__).parent / rel_path
    if not path.exists():
        return "none", "2560 / 500"
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_width, max_width))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92, optimize=True)
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return f'url("{uri}")', f"{img.width} / {img.height}"


WALL, RATIO = _wallpaper()      # embedded once as CSS variables, reused by the page and the hero

# Gradio's colour variables are overridden on the container, so this works in light and dark mode.
CSS = """
<style>
:root{
 --mm-wall:@@WALL@@;--mm-ratio:@@RATIO@@;
 /* page background: light baby blue gradient */
 --mm-page:linear-gradient(135deg,#f2f9ff 0%,#d6ecff 40%,#b9dcfb 75%,#a2cdf4 100%);
 /* one water-glass recipe, used by every chart panel, card and control bar */
 --mm-water-bg:linear-gradient(155deg,rgba(52,108,170,.97) 0%,rgba(40,90,150,.97) 45%,rgba(32,76,130,.97) 100%);
 --mm-water-line:rgba(150,210,240,.32);
 --mm-water-shadow:0 8px 24px rgba(30,80,140,.22),inset 0 1px 0 rgba(200,230,255,.24);
 --mm-water-blur:blur(16px) saturate(1.5);
}
html,body{background:var(--mm-page) fixed !important;min-height:100%}
gradio-app{background:transparent !important}

/* ===== page: baby blue gradient; the photo appears only in the banner ===== */
.gradio-container{
 --body-background-fill:transparent;--background-fill-primary:#141418;--background-fill-secondary:#101014;
 --block-background-fill:transparent;--block-border-color:var(--mm-water-line);--block-radius:16px;
 --border-color-primary:rgba(150,210,240,.25);
 --body-text-color:#F3EEDF;--body-text-color-subdued:#B8B0A0;
 --block-label-text-color:#D4C9A8;--block-title-text-color:#D4C9A8;
 --color-accent:#FFF0B3;--color-accent-soft:rgba(255,240,179,.16);
 --panel-background-fill:transparent;
 /* controls: translucent water fields */
 --input-background-fill:rgba(255,255,255,.07);--input-border-color:rgba(150,210,240,.38);--input-radius:12px;
 --input-border-color-focus:#FFF0B3;--input-shadow-focus:0 0 0 2px rgba(255,240,179,.28);
 --checkbox-label-background-fill:rgba(255,255,255,.07);--checkbox-label-background-fill-hover:rgba(255,255,255,.13);
 --checkbox-label-background-fill-selected:rgba(255,240,179,.26);--checkbox-label-text-color:#F3EEDF;
 --checkbox-label-text-color-selected:#FFE08A;--checkbox-label-border-color:rgba(150,210,240,.38);
 --checkbox-label-border-color-selected:#FFF0B3;
 --checkbox-background-color:rgba(255,255,255,.07);--checkbox-background-color-selected:#FFF0B3;
 --checkbox-check:url("data:image/svg+xml,%3csvg viewBox='0 0 16 16' fill='%230B2A55' xmlns='http://www.w3.org/2000/svg'%3e%3cpath d='M12.2 4.8a1 1 0 010 1.4l-5 5a1 1 0 01-1.4 0l-2-2a1 1 0 111.4-1.4L6.5 9.1l4.3-4.3a1 1 0 011.4 0z'/%3e%3c/svg%3e");
 --checkbox-border-color:#FFF0B3;
 --button-primary-background-fill:linear-gradient(180deg,#FFF6CC,#FFE89A);
 --button-primary-background-fill-hover:linear-gradient(180deg,#FFFBE3,#FFEFB0);
 --button-primary-text-color:#0A0A0C;--button-primary-border-color:#FFF0B3;
 --button-secondary-background-fill:rgba(255,255,255,.08);--button-secondary-background-fill-hover:rgba(255,255,255,.15);
 --button-secondary-text-color:#F3EEDF;--button-secondary-border-color:rgba(150,210,240,.38);
 background:transparent !important;
 color:#F3EEDF;
}

/* ===== hero: the finished banner, shown as it is ===== */
.mm-hero{
 position:relative;overflow:hidden;border-radius:20px;width:100%;box-sizing:border-box;
 aspect-ratio:var(--mm-ratio);min-height:260px;
 display:flex;flex-direction:column;justify-content:flex-end;padding:clamp(18px,3vw,36px);
 border:1px solid var(--mm-water-line);box-shadow:0 14px 44px rgba(0,0,0,.5);
 background:
  linear-gradient(90deg,rgba(10,10,12,.35) 0%,rgba(10,10,12,0) 35%),
  var(--mm-wall) 70% center / cover no-repeat,
  #002254;
}
.mm-hero>*{position:relative;z-index:1}
.mm-hero,.mm-hero *{color:#F3EEDF !important}
.mm-hero .kick{color:#E8CF7A !important;font-size:13px;letter-spacing:.14em;text-transform:uppercase;font-weight:600;
 text-shadow:0 1px 6px rgba(0,0,0,.8)}
.mm-hero h1{font:800 clamp(28px,5vh,48px)/1.05 Georgia,serif;margin:4px 0 6px;
 text-shadow:0 2px 24px rgba(255,240,179,.45),0 2px 6px rgba(0,0,0,.65)}
.mm-hero p{margin:0;max-width:520px;opacity:.92;text-shadow:0 1px 8px rgba(0,0,0,.8)}
@media (max-width:700px){.mm-hero{aspect-ratio:auto;min-height:320px;background-position:65% center}}

/* ===== water glass for charts, maps and graphs ===== */
.gradio-container .block:not(.hide-container){
 position:relative;isolation:isolate;background:transparent !important;
 border:1px solid var(--mm-water-line) !important;border-radius:16px !important;box-shadow:var(--mm-water-shadow) !important;
}
/* the blur lives on a layer behind the content, never on the component itself (see dropdown note below) */
.gradio-container .block:not(.hide-container)::before{
 content:"";position:absolute;inset:0;z-index:-1;border-radius:inherit;pointer-events:none;
 background:var(--mm-water-bg);backdrop-filter:var(--mm-water-blur);-webkit-backdrop-filter:var(--mm-water-blur);
}
/* water sheen on charts: a soft light reflection from the top-left corner and faint ripples */
.gradio-container .block:has(.js-plotly-plot)::after{
 content:"";position:absolute;inset:0;z-index:-1;border-radius:inherit;pointer-events:none;
 background:radial-gradient(90% 55% at 8% 0%,rgba(255,255,255,.14),transparent 60%),
  repeating-linear-gradient(172deg,rgba(255,255,255,.03) 0 2px,transparent 2px 14px);
}
.gradio-container .form,.gradio-container .html-container,.gradio-container .prose{
 background:transparent !important;border:0 !important;box-shadow:none !important;
}
.gradio-container .html-container{padding:0 !important}          /* cards line up with the chart panels */
/* a field's inner <label class="block"> is not a panel of its own */
.gradio-container .block:not(.hide-container) .block{background:transparent !important;border:0 !important;box-shadow:none !important}
.gradio-container .block:not(.hide-container) .block::before{display:none !important}
.gradio-container .plot-container,.gradio-container .js-plotly-plot,.gradio-container .plotly,
.gradio-container .svg-container,.gradio-container .main-svg,.gradio-container .bg{
 background:transparent !important;fill:transparent !important;
}
/* cards drawn by the tabs (KPIs, podium, banners, profile, venue, result) use the same glass */
.gradio-container .kpi,.gradio-container .pod,.gradio-container .mm-ban,
.gradio-container .mm-prof,.gradio-container .mm-arena,.gradio-container .mm-res{
 background:var(--mm-water-bg) !important;border-color:var(--mm-water-line) !important;
 box-shadow:var(--mm-water-shadow) !important;backdrop-filter:var(--mm-water-blur);-webkit-backdrop-filter:var(--mm-water-blur);
}
.gradio-container .kpi{border-bottom-color:#FFF0B3 !important}

/* ===== filter bar: one water bar, controls float on it ===== */
.mm-filters{
 position:relative;z-index:50;padding:12px 14px !important;background:transparent !important;
 border:1px solid var(--mm-water-line) !important;border-radius:18px !important;box-shadow:var(--mm-water-shadow) !important;
}
.mm-filters::before{
 content:"";position:absolute;inset:0;z-index:-1;border-radius:inherit;pointer-events:none;
 background:var(--mm-water-bg);backdrop-filter:var(--mm-water-blur);-webkit-backdrop-filter:var(--mm-water-blur);
}
.gradio-container .mm-filters .form,.gradio-container .mm-filters .block:not(.hide-container){
 background:transparent !important;border:0 !important;box-shadow:none !important}
.gradio-container .mm-filters .block:not(.hide-container)::before{display:none !important}

/* medal type: the three buttons share the whole column equally */
.gradio-container .mm-medals [data-testid="checkbox-group"],.gradio-container .mm-medals .wrap{
 display:flex !important;flex-wrap:nowrap !important;width:100% !important;gap:12px !important}
.gradio-container .mm-medals [data-testid="checkbox-group"]>label,.gradio-container .mm-medals .wrap>label{
 flex:1 1 0 !important;justify-content:center;min-height:42px;box-sizing:border-box}

/* dropdown lists: Gradio positions them with position:fixed, which breaks as soon as any ancestor has
   backdrop-filter. So no ancestor of a dropdown has one, and the block holding an open list is raised. */
.gradio-container .block:has(.options){z-index:100}
.gradio-container .options{
 background:rgba(10,22,40,.95) !important;border:1px solid var(--mm-water-line) !important;border-radius:12px !important;
 box-shadow:0 14px 40px rgba(0,0,0,.6) !important;
}
.gradio-container .options li,.gradio-container .options [role="option"]{background:transparent !important;color:#F3EEDF !important}
.gradio-container .options li:hover,.gradio-container .options li.active,.gradio-container .options li.selected,
.gradio-container .options [role="option"][aria-selected="true"]{background:rgba(255,240,179,.16) !important;color:#FFE08A !important}
.gradio-container .token{background:rgba(255,240,179,.20) !important;border:1px solid rgba(255,240,179,.50) !important;color:#F3EEDF !important}

/* ===== tabs: a thin water strip, gold underline on the active one ===== */
div[role="tablist"]{
 background:rgba(40,90,150,.96) !important;backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
 border:1px solid rgba(150,210,240,.25) !important;border-radius:14px;padding:4px 6px;
}
button[role="tab"]{color:#C9C2B2 !important;font-weight:600 !important;border-radius:10px !important;
 background:transparent !important;border:none !important}
button[role="tab"][aria-selected="true"]{background:rgba(255,240,179,.15) !important;color:#FFE08A !important;
 border-bottom:3px solid #FFF0B3 !important}
/* tabs share the whole bar equally */
.gradio-container .tab-wrapper,.gradio-container div[role="tablist"]{width:100% !important}
.gradio-container div[role="tablist"]{display:flex !important}
.gradio-container div[role="tablist"] button[role="tab"]{flex:1 1 0 !important;justify-content:center;text-align:center}
/* ===== text that sits straight on the pale page: dark navy ===== */
.gradio-container .md,.gradio-container .md *{color:#0B2A55 !important}
/* ...but Markdown inside a navy card stays light */
.gradio-container .block:not(.hide-container) .md,
.gradio-container .block:not(.hide-container) .md *{color:#F3EEDF !important}
/* accordion titles sit on navy cards */
.gradio-container .block:not(.hide-container) .label-wrap,
.gradio-container .block:not(.hide-container) .label-wrap *{color:#F3EEDF !important}
/* secondary buttons (Helpful / Not helpful) */
.gradio-container button.secondary{
 background:rgba(40,90,150,.96) !important;color:#F3EEDF !important;border:1px solid var(--mm-water-line) !important}
.gradio-container button.secondary:hover{background:rgba(52,108,170,1) !important}
/* score bar on the AI tab */
.gradio-container .mm-res .fill{background:linear-gradient(90deg,#FFE89A,#FFF6CC) !important}
/* phones and narrow windows: side-by-side cards go under each other */
@media (max-width:800px){
 .gradio-container .row{flex-direction:column !important}
 .gradio-container .row>*{width:100% !important;min-width:0 !important;flex:0 0 auto !important}
}
</style>
"""

HERO = """
<div class="mm-hero">
 <div class="kick">Paris · 26 July – 11 August 2024</div>
 <h1>MedalMind</h1>
 <p>Explore the Paris Games by country, sport and athlete, then ask a model who is likely to reach the podium.</p>
</div>
"""

with gr.Blocks(title="MedalMind - Paris 2024") as demo:
    gr.HTML(CSS.replace("@@WALL@@", WALL).replace("@@RATIO@@", RATIO) + HERO)

    with gr.Row(elem_classes="mm-filters") as filter_bar:
        nocs = gr.Dropdown(country_choices, multiselect=True, label="Country (empty = all)")
        sports = gr.Dropdown(sport_choices, multiselect=True, label="Sport (empty = all)")
        medal_types = gr.CheckboxGroup(MEDAL_ORDER, value=MEDAL_ORDER, label="Medal type",
                                       elem_classes="mm-medals")
    filters = [nocs, sports, medal_types]

    tabs = []                                            # (update_fn, outputs) of every tab
    with gr.Tab("Overview") as t1:
        tabs.append(overview.build_tab(athletes, medals))
    with gr.Tab("Global & Continental") as t2:
        tabs.append(global_analysis.build_tab(athletes, medals))
    with gr.Tab("Athletes") as t3:
        tabs.append(athletes_tab.build_tab(athletes, medals))
    with gr.Tab("Arena & Schedule") as t4:
        tabs.append(arena.build_tab(athletes, medals))
    with gr.Tab("AI Predictor") as t5:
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
    demo.launch(
        server_name="0.0.0.0",                          # accept visitors from outside
       server_port=int(os.environ.get("PORT", 7860)),  # use Render's door number
    )