"""Tab 5 - AI Predictor: XGBoost prediction, SHAP explanations and W&B feedback."""

from html import escape
from pathlib import Path
import os
import re

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import joblib
import wandb

from src.ml.predict import predict_medal
from src.ml.explain import explain_medal
from src.ml.split import load_modelling_table, split_data
from src.ml.validation import build_limits, validate_inputs


# ============================================================
# 1. CONFIGURATION
# ============================================================

NAVY, INK = "#0A0A0C", "#F3EEDF"

WANDB_ENTITY = "fz-sekehal-cole-sup-rieure-en-informatique-sidi-bel-abbes"
WANDB_PROJECT = "paris2024-olympics"


# ============================================================
# 2. FEATURE IMPORTANCE
# ============================================================

def load_feature_importance():
    """Load global feature importance from the saved model."""

    root = Path(__file__).resolve().parents[2]
    model_path = root / "models" / "model.joblib"

    artifact = joblib.load(model_path)
    importance = artifact["importance"]

    importance_df = pd.DataFrame(
        list(importance.items()),
        columns=["Feature", "Importance"]
    )

    return importance_df.sort_values(
        by="Importance",
        ascending=True
    )


def create_feature_importance_chart():
    """Create the global horizontal feature-importance chart."""

    importance_df = load_feature_importance()

    fig = go.Figure(
        go.Bar(
            x=importance_df["Importance"],
            y=importance_df["Feature"],
            orientation="h",
            marker_color="#579BDE",
            text=importance_df["Importance"].apply(
                lambda value: f"{value:.3f}"
            ),
            textposition="outside"
        )
    )

    fig.update_layout(
        title="Top Features Influencing the Prediction",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK),
        xaxis_title="Drop in PR-AUC when shuffled",
        yaxis_title="Feature",
        height=350,
        margin=dict(l=30, r=50, t=55, b=40)
    )

    return fig


# ============================================================
# 3. INDIVIDUAL SHAP EXPLANATION
# ============================================================

def clean_feature_label(label):
    """Remove unwanted numeric suffixes from displayed feature labels."""

    label = str(label)

    superscript_translation = str.maketrans({
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9"
    })

    label = label.translate(superscript_translation)
    label = re.sub(r"\^?\d+$", "", label)

    return label.strip()


def create_shap_chart(explanation_df):
    """Create a horizontal chart for one prediction's grouped SHAP values."""

    chart_df = explanation_df.sort_values(
        by="SHAP value",
        ascending=True
    ).copy()

    chart_df["Feature"] = chart_df["Feature"].apply(
        clean_feature_label
    )

    bar_colors = [
        "#E07A7A" if value < 0 else "#62B58A"
        for value in chart_df["SHAP value"]
    ]

    fig = go.Figure(
        go.Bar(
            x=chart_df["SHAP value"],
            y=chart_df["Feature"],
            orientation="h",
            marker_color=bar_colors,
            text=chart_df["SHAP value"].apply(
                lambda value: f"{value:+.3f}"
            ),
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "SHAP value: %{x:+.4f}<extra></extra>"
            )
        )
    )

    fig.add_vline(
        x=0,
        line_width=1,
        line_color="white",
        opacity=0.7
    )

    fig.update_layout(
        title="How Each Feature Influenced This Prediction",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK),
        xaxis_title="SHAP value (model output scale)",
        yaxis_title="Feature",
        height=350,
        margin=dict(l=30, r=55, t=55, b=45),
        showlegend=False
    )

    return fig


def create_shap_summary(explanation_df):
    """Create a simple explanation of the strongest SHAP contribution."""

    if explanation_df.empty:
        return "SHAP could not identify feature contributions."

    strongest = explanation_df.iloc[0]
    feature_name = clean_feature_label(strongest["Feature"])

    direction = (
        "toward the medal class"
        if float(strongest["SHAP value"]) >= 0
        else "away from the medal class"
    )

    return (
        f"**SHAP explanation:** {feature_name} had the strongest contribution, "
        f"pushing the model output {direction}. "
        "Positive values push the output toward the medal class, while "
        "negative values push it away. These contributions do not establish "
        "causation."
    )


def _placeholder_figure(title, hint, height=300):
    """Create an empty chart."""

    fig = go.Figure()

    fig.add_annotation(
        text=f"✨ {hint}",
        showarrow=False,
        font=dict(size=15, color=INK)
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        font=dict(color=INK),
        title=dict(
            text=title,
            x=0.02,
            font=dict(size=18, family="Georgia, serif")
        ),
        margin=dict(l=20, r=20, t=55, b=20)
    )

    return fig


def create_shap_fallback():
    """Use global Feature Importance if individual SHAP fails."""

    try:
        return create_feature_importance_chart()

    except Exception as error:
        print(f"Feature-importance fallback error: {error}")

        return _placeholder_figure(
            "SHAP explanation unavailable",
            "The explanation chart could not be loaded.",
            height=350
        )


# ============================================================
# 4. RESULT CARD STYLE
# ============================================================

CSS = """<style>
.mm-res{border-radius:16px;padding:20px;
 background:linear-gradient(160deg,rgba(40,90,120,.28),rgba(20,50,80,.20) 50%,rgba(15,35,60,.30));
 backdrop-filter:blur(18px) saturate(1.35);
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


# ============================================================
# 5. PREDICTION RESULT
# ============================================================

def result_card_html(
    verdict="Ready to predict",
    probability=None,
    threshold=None,
    error=None
):
    """Display the prediction and its decision threshold."""

    if error:
        return (
            f'{CSS}<div class="mm-res">'
            f'<div class="kick muted">Input error</div>'
            f'<div class="verdict">Please check your inputs</div>'
            f'<p>{escape(str(error))}</p>'
            f'</div>'
        )

    if probability is None:
        return (
            f'{CSS}<div class="mm-res">'
            f'<div class="kick muted">AI Predictor</div>'
            f'<div class="verdict">🏅 Ready to predict</div>'
            f'<p class="muted">Enter an athlete profile and click Predict.</p>'
            f'</div>'
        )

    percentage = probability * 100
    threshold_percentage = threshold * 100

    icon = "🥇" if probability >= threshold else "🎯"

    return (
        f'{CSS}<div class="mm-res">'
        f'<div class="kick muted">Model prediction</div>'
        f'<div class="verdict">{icon} {escape(verdict)}</div>'
        f'<div class="muted">Model score (not a real chance of winning): '
        f'<b>{probability:.2f}</b></div>'
        f'<div class="track">'
        f'<div class="fill" style="width:{percentage:.1f}%"></div>'
        f'<div class="thr" style="left:{threshold_percentage:.1f}%"></div>'
        f'</div>'
        f'<div class="scale muted">'
        f'<span>0</span>'
        f'<span>Threshold: {threshold:.2f}</span>'
        f'<span>1</span>'
        f'</div></div>'
    )


# ============================================================
# 6. WEIGHTS & BIASES PREDICTION LOGGING
# ============================================================

def log_prediction(
    age,
    gender,
    height,
    discipline,
    country_code,
    prediction,
    probability,
    threshold
):
    """Log one prediction to the W&B project."""

    if not os.getenv("WANDB_API_KEY"):
        print("W&B logging skipped: WANDB_API_KEY is not configured.")
        return False

    run = None

    try:
        run = wandb.init(
            entity=WANDB_ENTITY,
            project=WANDB_PROJECT,
            job_type="prediction",
            reinit=True
        )

        run.log({
            "input/age": age,
            "input/gender": gender,
            "input/height": height,
            "input/discipline": discipline,
            "input/country_code": country_code,
            "prediction/medal": prediction,
            "prediction/probability": probability,
            "prediction/threshold": threshold
        })

        print("Prediction successfully logged to W&B.")
        return True

    except Exception as error:
        print(f"W&B logging error: {error}")
        return False

    finally:
        if run is not None:
            run.finish()


# ============================================================
# 7. USER FEEDBACK LOGGING
# ============================================================

def log_feedback(feedback, prediction_data):
    """Log user feedback and its associated prediction to W&B."""

    if not prediction_data:
        return False

    if not os.getenv("WANDB_API_KEY"):
        print("W&B feedback skipped: WANDB_API_KEY is not configured.")
        return False

    run = None

    try:
        run = wandb.init(
            entity=WANDB_ENTITY,
            project=WANDB_PROJECT,
            job_type="user_feedback",
            reinit=True
        )

        run.log({
            "feedback/rating": feedback,
            "feedback/helpful": 1 if feedback == "positive" else 0,
            "input/age": prediction_data["age"],
            "input/gender": prediction_data["gender"],
            "input/height": prediction_data["height"],
            "input/discipline": prediction_data["discipline"],
            "input/country_code": prediction_data["country_code"],
            "prediction/medal": prediction_data["prediction"],
            "prediction/probability": prediction_data["probability"],
            "prediction/threshold": prediction_data["threshold"]
        })

        print(f"User feedback successfully logged: {feedback}")
        return True

    except Exception as error:
        print(f"W&B feedback error: {error}")
        return False

    finally:
        if run is not None:
            run.finish()


def _submit_feedback(feedback, prediction_data):
    """Handle a user's thumbs-up or thumbs-down feedback."""

    if not prediction_data:
        return "⚠️ Please make a prediction before giving feedback."

    logged = log_feedback(feedback, prediction_data)

    if logged and feedback == "positive":
        return "👍 Thank you! Your positive feedback was recorded."

    if logged:
        return "👎 Thank you! Your feedback was recorded."

    return (
        "Feedback could not be recorded. "
        "Please check the W&B configuration."
    )


# ============================================================
# 8. PREDICTION FUNCTION
# ============================================================

def _predict_from_form(age, gender, height, discipline, country_code, limits):
    """Predict, log to W&B, and generate an individual SHAP explanation."""

    try:
        # Check the form before it reaches the model.
        check = validate_inputs(age, gender, discipline, country_code, height, limits)
        if not check.ok:
            raise ValueError(" ".join(check.errors))
        age, height = check.values["age"], check.values["height"]   # height is NaN when ignored

        prediction, probability, threshold = predict_medal(
            age=age,
            height=height,
            gender=gender,
            discipline=discipline,
            country_code=country_code
        )

        verdict = (
            "Medal likely"
            if prediction == 1
            else "Medal not likely"
        )

        result = result_card_html(
            verdict=verdict,
            probability=probability,
            threshold=threshold
        )

        # Log the prediction to W&B.
        logged = log_prediction(
            age=age,
            gender=gender,
            height=height,
            discipline=discipline,
            country_code=country_code,
            prediction=prediction,
            probability=probability,
            threshold=threshold
        )

        explanation = (
            f"**Prediction:** {verdict}\n\n"
            f"**Model score:** {probability:.2f}\n\n"
            f"**Decision threshold:** {threshold:.2f}\n\n"
            "The model compares the model score with "
            "the threshold selected during validation.\n\n"
        )

        if logged:
            explanation += "**W&B:** Prediction successfully logged.\n\n"
        else:
            explanation += "**W&B:** Prediction was not logged.\n\n"

        # Calculate the individual SHAP explanation.
        try:
            shap_df, _base_value = explain_medal(
                age=age,
                height=height,
                gender=gender,
                discipline=discipline,
                country_code=country_code
            )

            shap_figure = create_shap_chart(shap_df)
            explanation += create_shap_summary(shap_df)

        except Exception as shap_error:
            print(f"SHAP explanation error: {shap_error}")

            shap_figure = create_shap_fallback()

            explanation += (
                "**SHAP:** Individual explanation is currently unavailable. "
                "The chart uses global Feature Importance as a fallback."
            )

        # Save the latest prediction for the feedback buttons.
        prediction_data = {
            "age": age,
            "gender": gender,
            "height": height,
            "discipline": discipline,
            "country_code": country_code,
            "prediction": prediction,
            "probability": probability,
            "threshold": threshold
        }

        if check.warnings:
            explanation += "\n\n" + "\n\n".join(f"ℹ️ {w}" for w in check.warnings)

        return result, explanation, shap_figure, prediction_data

    except Exception as error:
        return (
            result_card_html(error=str(error)),
            "Prediction could not be completed. Please check your inputs.",
            _placeholder_figure(
                "Individual SHAP Explanation",
                "Complete a valid prediction to see its explanation.",
                height=350
            ),
            None
        )


# ============================================================
# 9. BUILD AI PREDICTOR TAB
# ============================================================

def build_tab(athletes: pd.DataFrame, medals: pd.DataFrame):
    """Build the AI Predictor tab."""

    sports = sorted(
        athletes["discipline"].dropna().astype(str).unique().tolist()
    )

    countries = sorted(
        athletes["country_code"].dropna().astype(str).unique().tolist()
    )

    age_default = (
        float(athletes["age"].median())
        if "age" in athletes and athletes["age"].notna().any()
        else 24
    )

    height_default = (
        float(athletes["height"].median())
        if "height" in athletes and athletes["height"].notna().any()
        else 178
    )

    # Allowed values and ranges, taken from the training athletes only.
    limits = build_limits(split_data(load_modelling_table())[0])

    # --------------------------------------------------------
    # FORM AND PREDICTION RESULT
    # --------------------------------------------------------

    with gr.Row():

        # LEFT: Athlete form
        with gr.Column(scale=1):

            gr.Markdown("### 🏃 Line up an athlete")

            with gr.Row():

                age = gr.Number(
                    value=round(age_default, 1),
                    label="Age (years)"
                )

                gender = gr.Radio(
                    ["Female", "Male"],
                    value="Female",
                    label="Gender"
                )

            height = gr.Number(
                value=round(height_default, 1),
                label="Height (cm)"
            )

            with gr.Row():

                discipline = gr.Dropdown(
                    choices=sports,
                    value=sports[0] if sports else None,
                    label="Sport"
                )

                country_code = gr.Dropdown(
                    choices=countries,
                    value=countries[0] if countries else None,
                    label="Country (NOC)"
                )

            predict_btn = gr.Button(
                "Predict",
                variant="primary",
                size="lg"
            )

        # RIGHT: Prediction result
        with gr.Column(scale=1):

            result = gr.HTML(
                result_card_html()
            )

            explanation = gr.Markdown(
                "The prediction explanation will appear here."
            )

            with gr.Accordion("About this model", open=False):

                gr.Markdown(
                    """
                    This AI model uses five features:

                    - Age
                    - Height
                    - Gender
                    - Sport
                    - Country code

                    It uses an existing trained XGBoost classifier.

                    The model score is compared with
                    the decision threshold selected during validation.

                    A prediction is an estimate, not a guarantee
                    of an athlete's actual performance.
                    """
                )

    # --------------------------------------------------------
    # USER FEEDBACK
    # --------------------------------------------------------

    gr.Markdown("### Was this prediction helpful?")

    feedback_state = gr.State(value=None)

    with gr.Row():

        thumbs_up_btn = gr.Button(
            "👍 Helpful",
            variant="secondary"
        )

        thumbs_down_btn = gr.Button(
            "👎 Not helpful",
            variant="secondary"
        )

    feedback_status = gr.Markdown(
        "Make a prediction first, then share your feedback."
    )

    # --------------------------------------------------------
    # INDIVIDUAL SHAP EXPLANATION
    # --------------------------------------------------------

    gr.Markdown("### 🔍 Individual SHAP Explanation")

    shap_chart = gr.Plot(
        value=_placeholder_figure(
            "How Each Feature Influenced This Prediction",
            "Complete a prediction to see the individual SHAP contributions.",
            height=350
        )
    )

    gr.Markdown(
        "Positive SHAP values push the model output toward the medal class; "
        "negative values push it away. SHAP values describe model output "
        "contributions, not causal effects or percentage-point changes."
    )

    # --------------------------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------------

    gr.Markdown("### 📊 Feature Importance")

    feature_importance_chart = gr.Plot(
        value=create_feature_importance_chart()
    )

    # --------------------------------------------------------
    # FEATURE EXPLANATION
    # --------------------------------------------------------

    gr.Markdown("### 💡 Understanding the Features")

    gr.Markdown(
        """
        The model considers five features when estimating
        an athlete's probability of winning a medal:

        - **Country Code:** Identifies the country represented by the athlete.
        - **Discipline:** Identifies the sport in which the athlete competes.
        - **Height:** Represents the athlete's height in centimeters.
        - **Age:** Represents the athlete's age in years.
        - **Gender:** Indicates whether the athlete is male or female.

        **How to interpret feature importance?**

        Country code and discipline have the highest importance
        in this trained model, while gender has the lowest.

        Feature importance describes the model's overall use
        of each variable. It does not establish causation
        or guarantee an athlete's performance.
        """
    )

    # --------------------------------------------------------
    # CONNECT PREDICTION BUTTON
    # --------------------------------------------------------

    predict_btn.click(
        fn=lambda *values: _predict_from_form(*values, limits),
        inputs=[
            age,
            gender,
            height,
            discipline,
            country_code
        ],
        outputs=[
            result,
            explanation,
            shap_chart,
            feedback_state
        ]
    )

    # --------------------------------------------------------
    # CONNECT FEEDBACK BUTTONS
    # --------------------------------------------------------

    thumbs_up_btn.click(
        fn=lambda data: _submit_feedback("positive", data),
        inputs=[feedback_state],
        outputs=[feedback_status]
    )

    thumbs_down_btn.click(
        fn=lambda data: _submit_feedback("negative", data),
        inputs=[feedback_state],
        outputs=[feedback_status]
    )

    # Keep the same interface contract as the other tabs.
    def update(nocs, sports_filter, medal_types):
        return []

    return update, []