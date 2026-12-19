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