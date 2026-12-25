"""Tab 3 - Athletes: search, profile and statistics."""

from html import escape

import gradio as gr
import pandas as pd
import plotly.express as px

from src.ml.clustering import athlete_figure, cluster_sports
from src.ml.split import load_modelling_table


INK = "#F3EEDF"

GENDER_COLORS = {
    "Female": "#E879B9",
    "Male": "#579BDE",
    "Unknown": "#A0A0A0"
}

CARD_CSS = """<style>
.mm-prof {
    border-radius: 16px;
    padding: 20px;
    background: linear-gradient(
        160deg,
        rgba(40,90,120,.25),
        rgba(15,40,70,.22)
    );
    backdrop-filter: blur(18px);
    border: 1px solid rgba(140,200,230,.30);
    box-shadow: 0 8px 28px rgba(0,0,0,.22);
    overflow: hidden;
}
.mm-prof, .mm-prof * {
    color: #F3EEDF !important;
    box-sizing: border-box;
}
.mm-prof .top {
    display: flex;
    gap: 16px;
    align-items: center;
    flex-wrap: wrap;
}
.mm-prof .ava {
    width: 80px;
    height: 80px;
    border-radius: 50%;
    background: conic-gradient(#C9A227,#A8AFB8,#B0702F,#C9A227);
    display: grid;
    place-items: center;
    font-size: 35px;
    flex-shrink: 0;
}
.mm-prof h3 {
    font: 700 26px Georgia,serif;
    margin: 0;
    overflow-wrap: anywhere;
}
.mm-prof .tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    background: rgba(242,184,75,.25);
    font-size: 12px;
    margin: 6px 6px 0 0;
}
.mm-prof .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit,minmax(120px,1fr));
    gap: 10px;
    margin-top: 16px;
}
.mm-prof .tile {
    background: rgba(180,220,255,.08);
    border-radius: 10px;
    padding: 12px;
    min-width: 0;
    overflow-wrap: anywhere;
}
.mm-prof .tile b {
    display: block;
    font-size: 18px;
    margin-top: 5px;
    overflow-wrap: anywhere;
    word-break: break-word;
}
.mm-prof .tile span {
    font-size: 11px;
    letter-spacing: .1em;
    text-transform: uppercase;
}
</style>"""


def profile_card_html(p=None):

    if p is None:
        return CARD_CSS + """
        <div class="mm-prof">
            <h3>Select an athlete</h3>
            <p>Search and select an athlete to see their profile.</p>
        </div>
        """

    def value(key, suffix=""):

        v = p.get(key)

        if pd.isna(v):
            return "—"

        if key in ["age", "height", "weight"]:
            v = f"{float(v):.1f}"

        elif key in [
            "gold", "silver", "bronze",
            "n_medals", "n_disciplines"
        ]:
            v = str(int(v))

        else:
            v = str(v)

        return escape(v) + suffix

    def tile(label, val):
        return (
            f'<div class="tile">'
            f'<span>{label}</span>'
            f'<b>{val}</b>'
            f'</div>'
        )

    return (
        CARD_CSS
        + '<div class="mm-prof">'
        + '<div class="top">'
        + '<div class="ava">🏃</div>'
        + '<div>'
        + f'<h3>{value("name")}</h3>'
        + f'<span class="tag">{value("country")}</span>'
        + f'<span class="tag">{value("discipline")}</span>'
        + '</div></div>'

        + '<div class="grid">'
        + tile("Age", value("age"))
        + tile("Height", value("height", " cm"))
        + tile("Weight", value("weight", " kg"))
        + tile("Gender", value("gender"))
        + tile("Coach", value("coach"))
        + tile("Disciplines", value("n_disciplines"))
        + '</div>'

        + '<div class="grid">'
        + tile("🥇 Gold", value("gold"))
        + tile("🥈 Silver", value("silver"))
        + tile("🥉 Bronze", value("bronze"))
        + tile("Total medals", value("n_medals"))
        + '</div></div>'
    )


def _empty_figure(title, message):

    fig = px.scatter(title=title)

    fig.add_annotation(
        text=message,
        showarrow=False,
        font=dict(size=15, color=INK)
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK),
        height=380
    )

    return fig


def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):

    data = athletes.copy()

    if "is_competitor" in data.columns:
        data = data[data["is_competitor"] == True]

    data = data.reset_index(drop=True)
    data["code"] = data["code"].astype(str)

    def get_choices(df):

        choices = []

        for _, row in df.iterrows():

            label = (
                f'{row["name"]} — {row["country"]} '
                f'({row["discipline"]})'
            )

            choices.append((label, row["code"]))

        return choices

    initial_choices = get_choices(data)

    with gr.Row():

        with gr.Column(scale=1):

            athlete_search = gr.Dropdown(
                choices=initial_choices,
                label="🔎 Search an athlete",
                value=None,
                interactive=True,
                filterable=True,
                info="Search by athlete name, country or sport."
            )

            profile = gr.HTML(profile_card_html())

        with gr.Column(scale=1):

            sport_groups = cluster_sports(load_modelling_table())

            cluster_plot = gr.Plot(
                athlete_figure(sport_groups),
                show_label=False
            )
            gr.Markdown(
                "Sports grouped by average height and age. "
                "Sports without enough height data are not shown. "
                "Pick an athlete to see only their sport's group."
            )

    age_plot = gr.Plot(
        _empty_figure(
            "Age distribution by sport",
            "Age distribution will appear here."
        ),
        show_label=False
    )

    gender_plot = gr.Plot(
        _empty_figure(
            "Gender distribution",
            "Select filters to display gender statistics."
        ),
        show_label=False
    )

    def show_profile(code):

        if code is None:
            return profile_card_html(), athlete_figure(sport_groups)

        selected = data[data["code"] == str(code)]

        if selected.empty:
            return profile_card_html(), athlete_figure(sport_groups)

        athlete = selected.iloc[0].to_dict()

        return (
            profile_card_html(athlete),
            athlete_figure(sport_groups, athlete["discipline"])
        )

    athlete_search.change(
        show_profile,
        inputs=athlete_search,
        outputs=[profile, cluster_plot]
    )

    def update(nocs, sports, medal_types):

        filtered = data.copy()

        # Country filter
        if nocs:
            filtered = filtered[
                filtered["country_code"].isin(nocs)
            ]

        # Sport filter
        if sports:
            filtered = filtered[
                filtered["discipline"].isin(sports)
            ]

        # Medal type filter
        medal_columns = {
            "Gold": "gold",
            "Silver": "silver",
            "Bronze": "bronze"
        }

        if medal_types:

            selected_columns = [
                medal_columns[m]
                for m in medal_types
                if m in medal_columns
            ]

            if selected_columns:
                filtered = filtered[
                    filtered[selected_columns]
                    .fillna(0)
                    .sum(axis=1) > 0
                ]

        else:
            filtered = filtered.iloc[0:0]

        # Update athlete search choices
        choices = get_choices(filtered)

        # Gender distribution
        gender_data = (
            filtered["gender"]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("Gender")
            .reset_index(name="Athletes")
        )

        if gender_data.empty:

            gender_fig = _empty_figure(
                "Gender distribution",
                "No data for these filters."
            )

        else:

            gender_fig = px.pie(
                gender_data,
                names="Gender",
                values="Athletes",
                hole=0.55,
                title="Gender distribution",
                color="Gender",
                color_discrete_map=GENDER_COLORS
            )

            gender_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=INK)
            )

        # Age distribution by sport - horizontal violins
        age_data = filtered.dropna(
            subset=["age", "discipline"]
        ).copy()

        if age_data.empty:

            age_fig = _empty_figure(
                "Age distribution by sport",
                "No age data for these filters."
            )

        else:

            age_fig = px.violin(
                age_data,
                x="age",
                y="discipline",
                color="gender",
                orientation="h",
                box=True,
                points=False,
                violinmode="group",
                title="Age distribution by sport",
                color_discrete_map=GENDER_COLORS
            )

            age_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=INK),
                height=max(650, len(age_data["discipline"].unique()) * 35),
                xaxis_title="Age",
                yaxis_title="Sport",
                margin=dict(l=150, r=40, t=70, b=60),
                legend_title_text="Gender"
            )

        return (
            gr.update(choices=choices, value=None),
            profile_card_html(),
            gender_fig,
            age_fig
        )

    outputs = [
        athlete_search,
        profile,
        gender_plot,
        age_plot
    ]

    return update, outputs