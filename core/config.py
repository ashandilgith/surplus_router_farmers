"""Runtime configuration. Everything comes from environment variables so the
same code runs locally, on Render, and on Google Cloud Run without edits."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# SQLite locally / on Render free tier; on GCP set to a Cloud SQL Postgres URL, e.g.
# postgresql+psycopg2://user:pass@/anicast?host=/cloudsql/PROJECT:REGION:INSTANCE
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'anicast.db'}")

# Secret used to turn an ID number into an irreversible farmer key (HMAC-SHA256).
# MUST be set to a long random value in production (Render env var / GCP Secret Manager).
ID_HASH_SECRET = os.getenv("ID_HASH_SECRET", "dev-only-change-me")

# Passcode for the LGU / DA dashboard page (replace with proper auth on GCP: IAP).
ADMIN_PASSCODE = os.getenv("ADMIN_PASSCODE", "lgu-demo")

MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))

# Forecast horizons in weeks. 12 weeks ~ "if I plant now, what is the price near harvest".
HORIZONS = (4, 8, 12)
