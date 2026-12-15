import sqlite3
from datetime import datetime
from config import DB_PATH


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    """Initialize SQLite tables for dataset imports, model training, evaluation, and predictions."""
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS dataset_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                source_name TEXT,
                row_count INTEGER,
                attrition_rate REAL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                model_name TEXT,
                accuracy REAL,
                precision_score REAL,
                recall_score REAL,
                f1_score REAL,
                roc_auc REAL,
                is_selected INTEGER DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                department TEXT,
                job_role TEXT,
                monthly_income INTEGER,
                overtime TEXT,
                predicted_attrition TEXT,
                probability REAL
            )
        """)
        conn.commit()


def log_dataset_import(source_name: str, row_count: int, attrition_rate: float):
    init_db()
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO dataset_history (timestamp, source_name, row_count, attrition_rate) VALUES (?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), source_name, row_count, attrition_rate),
        )


def log_model_evaluation(results: list[dict], best_model_name: str):
    init_db()
    ts = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        for r in results:
            conn.execute(
                """INSERT INTO model_history
                (timestamp, model_name, accuracy, precision_score, recall_score, f1_score, roc_auc, is_selected)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ts,
                    r["model_name"],
                    r["accuracy"],
                    r["precision"],
                    r["recall"],
                    r["f1_score"],
                    r["roc_auc"],
                    1 if r["model_name"] == best_model_name else 0,
                ),
            )


def log_prediction(department: str, job_role: str, monthly_income: int, overtime: str, pred: str, prob: float):
    init_db()
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO prediction_history
            (timestamp, department, job_role, monthly_income, overtime, predicted_attrition, probability)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now().isoformat(timespec="seconds"), department, job_role, monthly_income, overtime, pred, prob),
        )


def fetch_table(table_name: str) -> list[tuple]:
    init_db()
    with get_connection() as conn:
        return conn.execute(f"SELECT * FROM {table_name} ORDER BY id DESC LIMIT 50").fetchall()
