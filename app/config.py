"""Settings from environment variables (load local .env file)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")

PORT = int(os.getenv("PORT", "8000"))
HOST = os.getenv("HOST", "0.0.0.0")
POLICY_DIR = Path(os.getenv("POLICY_DIR", ROOT / "policies"))
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_CACHE = os.getenv("EMBEDDING_CACHE", str(ROOT / ".cache" / "fastembed"))
TOP_K = int(os.getenv("TOP_K", "8"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "25"))
