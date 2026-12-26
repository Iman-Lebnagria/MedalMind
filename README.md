<div align="center">

# 🏅 MedalMind

### Paris 2024 Olympics Dashboard and Medal Predictor

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/App-Gradio-F97316)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-189FDD)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

<img src="assets/screenshot.png" alt="MedalMind interface" width="85%">

</div>

---

## Overview

**MedalMind** explores the Paris 2024 Olympic Games by country, sport and athlete, and uses a machine learning model to estimate whether an athlete profile is likely to win a medal.

- Four analytics tabs with filters for country, sport and medal type.
- A medal / no-medal **XGBoost** classifier with a decision threshold chosen on validation data.
- An AI tab that returns a prediction, a model score, a **SHAP** explanation and a feedback button.
- A **KMeans** clustering model that groups sports by their athletes’ average height and age.
- Experiment tracking and prediction logging with **Weights & Biases**.

## Live Demo

<div align="center">

| Web App | Scan to Open |
|:--|:--:|
| **[Open MedalMind](https://medalmind.onrender.com/)** | <img src="assets/Qrcode.png" alt="QR code to open MedalMind" width="140"> |

</div>

> The app runs on Render's free plan. If it has been idle, the first load can take about a minute.

## What's Inside

| Tab | What it shows |
|:--|:--|
| **Overview** | Key figures, medal podium, medal distribution, top 10 standings |
| **Global & Continental** | Medal globe and map, continent → country → sport sunburst, bar charts |
| **Athletes** | Athlete search and profile, age and gender charts, sport body-profile clusters |
| **Arena & Schedule** | Competition schedule and venues |
| **AI Predictor** | Medal prediction from age, height, gender, sport and country |

**The Games in numbers:** 10,921 athletes · 206 countries · 45 sports · 329 events · 1,044 medals.

## Method

- **Dataset:** [Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) (Kaggle).
- **Target:** whether an athlete won a medal.
- **Features (5):** age, height, gender, sport and country. Medal-derived values are never used as features.
- **Pre-processing:** median imputation and scaling for numbers, one-hot encoding for categories.
- **Split:** about 70 / 15 / 15 (train / validation / test), stratified so each part has a similar medal share, with a fixed seed. Athletes with the same country, sport and gender stay in one part, so a team result cannot leak between them.
- **Imbalance:** class weights.
- **Metrics:** F1, ROC-AUC and PR-AUC, since accuracy is misleading when most athletes win no medal.

## Results

<div align="center">

| ROC-AUC | PR-AUC | F1 | Decision threshold |
|:--:|:--:|:--:|:--:|
| 0.602 | 0.249 | 0.331 | 0.122 |

</div>

Scores are on the test set. Predicting medals from basic athlete information is hard, so performance is modest: a ROC-AUC of 0.5 would be random guessing.

## Clustering: Sports by Body Profile

A second, unsupervised model groups sports with similar athletes.

- **Algorithm:** KMeans with 3 groups, on the standardised average height and age of each sport.
- **Data used:** only sports with at least 20 athletes of known height and age. No values are filled in.
- **Why not weight:** it is recorded for only about 3% of athletes.
- **Quality:** silhouette score of TBD.
- **In the app:** the Athletes tab shows all groups, and picking an athlete shows the group of their sport.

To print the groups and log them to Weights & Biases (needs your API key):

```bash
python -m src.ml.clustering
```

## Repository Structure

```
MedalMind/
├── app.py                 # App entry point: filters, tabs and styling
├── assets/                # Banner, screenshot and QR code
├── data/                  # Dataset files
├── docs/                  # Project documentation
├── models/                # Trained model (model.joblib)
├── notebooks/             # Exploration and experiments
├── scripts/               # Data and utility scripts
├── src/
│   ├── data/              # Loading and filtering
│   ├── ml/                # Features, training, clustering, evaluation, prediction
│   ├── monitoring/        # Weights & Biases logging
│   ├── tabs/              # One module per tab
│   └── config.py
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

## Getting Started

```bash
git clone https://github.com/YOUR-USERNAME/MedalMind.git
cd MedalMind
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The app runs at `http://localhost:7860`.

### Weights & Biases (optional)

The app works without it. To log predictions and feedback, set your key before starting:

```bash
export WANDB_API_KEY=your_key_here   # Windows PowerShell: $env:WANDB_API_KEY="your_key_here"
python app.py
```

Never commit your key.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Limitations

- The model uses only basic information. It ignores form, training, injuries and past results.
- The model score is **not** a real probability of winning.
- Height is missing for some sports, where it does not affect the prediction.
- Explanations show what the model uses, not what causes success.
- The data covers a single edition of the Games.

## Team

| Member | Role |
|:--|:--|
| Lebnagria Iman | Data and Analytics Lead: merged data, filters, analytics tabs, evaluation, sweep |
| Maidi Israe | App and Deployment Lead: features, AI tab, explanations, deployment |
| Sekehal Fatima Zahra | ML and MLOps Lead: model, W&B, athletes tab, monitoring |

## Acknowledgements

Dataset: [Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) by piterfm on Kaggle, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We cleaned and merged the files, and added medal labels and continents.

## License

- **Code:** [MIT License](./LICENSE).
- **Data:** files adapted from the dataset above are shared under CC BY-NC-SA 4.0, for non-commercial use only.

Olympic and Paris 2024 symbols belong to their owners. This is a student project and is not affiliated with them.