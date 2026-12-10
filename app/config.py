
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Application settings
APP_ENV = os.getenv("APP_ENV", "development")

# PostgreSQL settings
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "cm5_assistant")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD")

# ChromaDB settings
CHROMA_PATH = BASE_DIR / os.getenv("CHROMA_PATH", "storage/chroma")

# PDF settings
PDF_PATH = BASE_DIR / os.getenv(
    "PDF_PATH", "data/cm5_datasheet.pdf"
)

# OpenRouter settings
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL")

# Agent settings
MAX_RETRIEVAL_RETRIES = int(
    os.getenv("MAX_RETRIEVAL_RETRIES", "2")
)

# Other storage paths
STORAGE_PATH = BASE_DIR / "storage"
FIGURES_PATH = STORAGE_PATH / "figures"
REPORTS_PATH = STORAGE_PATH / "reports"

# Create required storage directories
for directory in [
    STORAGE_PATH,
    CHROMA_PATH,
    FIGURES_PATH,
    REPORTS_PATH,
]:
    directory.mkdir(parents=True, exist_ok=True)
