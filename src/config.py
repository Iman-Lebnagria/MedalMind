# src/config.py
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

GAMES_START = "2024-07-26"   # age is computed on the opening day
SEED = 42
WANDB_PROJECT = "paris2024-olympics"

# shared by every chart so medals look the same on all tabs
MEDAL_ORDER = ["Gold", "Silver", "Bronze"]
MEDAL_COLORS = {"Gold": "#D4AF37", "Silver": "#A8A9AD", "Bronze": "#CD7F32"}
# Shared dataset columns
ATHLETES_COLUMNS = [
    "code", "name", "gender", "country_code", "country",
    "continent", "height", "weight", "age", "discipline",
    "n_disciplines", "coach", "function", "is_competitor",
    "n_medals", "best_medal", "won_medal", "label_unclear",
]

MEDALS_COLUMNS = [
    "medal", "medal_date", "name", "gender", "discipline",
    "event", "event_type", "code", "country_code", "country",
    "continent",
]

# Shared filter column names
COUNTRY_COLUMN = "country_code"
SPORT_COLUMN = "discipline"
MEDAL_COLUMN = "medal"
# ============================================================
# SHARED FUNCTION CONTRACTS
# ============================================================

# 1. Data filtering
# Implemented in src/data/filters.py
# filter_data(df, nocs=None, sports=None, medals=None) -> pd.DataFrame

# 2. Dashboard tabs
# Implemented by each module in src/tabs/
# build_tab(athletes, medals) -> (update_fn, outputs)

# 3. AI prediction
# Future contract: to be implemented by the ML team
# predict(inputs) -> prediction result


