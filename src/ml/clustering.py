# src/ml/clustering.py
"""Group sports by body profile (average height and age) with KMeans.

Weight is not used: it is filled for only about 3% of athletes. Sports without height data are left out
(no filled-in values here).

    python -m src.ml.clustering          # prints the groups and logs them to W&B
    In the app:  fig = cluster_figure(cluster_sports(athletes_table))
"""
import pandas as pd
import plotly.express as px
import wandb
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.ml.split import load_modelling_table
from src.monitoring.wandb_logger import start_run

COLS = ["height", "age"]
N_CLUSTERS = 3
MIN_ATHLETES = 20      # a sport needs this many known heights to have a reliable average


def cluster_sports(df: pd.DataFrame, k: int = N_CLUSTERS) -> pd.DataFrame:
    """One row per sport: average height and age, number of athletes used, and its group."""
    known = df.dropna(subset=COLS)
    sports = known.groupby("discipline").agg(height=("height", "mean"), age=("age", "mean"),
                                             athletes=("height", "size"))
    sports = sports[sports["athletes"] >= MIN_ATHLETES].reset_index()
    X = StandardScaler().fit_transform(sports[COLS])
    labels = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)
    sports["group"] = [f"Group {i + 1}" for i in labels]
    sports.attrs["silhouette"] = float(silhouette_score(X, labels))
    return sports


GROUP_COLORS = {"Group 1": "#EF553B", "Group 2": "#636EFA", "Group 3": "#00CC96"}


def cluster_figure(sports: pd.DataFrame):
    fig = px.scatter(sports, x="height", y="age", color="group", text="discipline", hover_data=["athletes"], color_discrete_map=GROUP_COLORS,
                     title="Sports grouped by average height and age",
                     labels={"height": "Average height (cm)", "age": "Average age (years)"})
    fig.update_traces(textposition="top center", textfont=dict(size=11), marker=dict(size=10))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#F3EEDF"), height=460, legend=dict(orientation="h", y=-0.2, title_text=""))
    fig.update_xaxes(gridcolor="rgba(140,200,230,0.20)")
    fig.update_yaxes(gridcolor="rgba(140,200,230,0.20)")
    return fig


def athlete_figure(sports: pd.DataFrame, sport: str | None = None):
    """No athlete: every group. Athlete picked: only the group of their sport, with the sport marked."""
    if sport is None:
        return cluster_figure(sports)
    mine = sports[sports["discipline"] == sport]
    if mine.empty:                      # no height data for this sport, so it belongs to no group
        fig = cluster_figure(sports)
        fig.update_layout(title=f"{sport}: not enough height data")
        return fig
    group = mine.iloc[0]["group"]
    fig = cluster_figure(sports[sports["group"] == group])
    fig.add_scatter(x=mine["height"], y=mine["age"], mode="markers", hoverinfo="skip", showlegend=False,
                    marker=dict(symbol="star", size=20, color="#FFE08A"))
    fig.update_layout(title=f"{sport} belongs to {group}")
    return fig


def main() -> None:
    sports = cluster_sports(load_modelling_table())
    print(sports.sort_values(["group", "height"]).round(1).to_string(index=False))
    print("silhouette:", round(sports.attrs["silhouette"], 3))
    run = start_run(name="iman-kmeans-clustering", config={"k": N_CLUSTERS, "features": COLS},
                    job_type="clustering", tags=["clustering"])
    run.summary["silhouette"] = sports.attrs["silhouette"]
    run.log({"sport_groups": wandb.Table(dataframe=sports), "sport_clusters": cluster_figure(sports)})
    run.finish()


if __name__ == "__main__":
    main()