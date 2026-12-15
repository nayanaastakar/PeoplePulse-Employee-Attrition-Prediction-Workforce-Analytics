from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_employee_data.csv"
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_attrition_model.joblib"
DB_PATH = BASE_DIR / "data" / "peoplepulse.db"

RANDOM_STATE = 42
TEST_SIZE = 0.2

THEME_COLORS = {
    "bg_dark": "#0f172a",
    "card_bg": "#1e293b",
    "primary": "#7c3aed",
    "secondary": "#38bdf8",
    "accent_danger": "#f43f5e",
    "accent_success": "#10b981",
}
