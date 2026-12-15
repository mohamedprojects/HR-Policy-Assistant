# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2] # project root directory

class Settings(BaseSettings):
    # --- keys ---
    google_api_key: str = ""
    tavily_api_key: str = ""
    pinecone_api_key: str = ""

    # --- models ---
    gemini_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384          # MiniLM outputs 384 numbers per text

    # --- vector DB ---
    pinecone_index_name: str = "hr-policy-assistant"
    pinecone_namespace: str = "company-hr-kb"

    # --- agent behaviour ---
    top_k: int = 4          # how many chunks to retrieve
    max_retries: int = 1    # how many times the agent may rewrite + retry

    # --- app ---
    admin_api_key: str = ""           # empty = admin endpoints are disabled
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")
    upload_dir: str = str(BASE_DIR / "uploads")
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")

    app_name: str = "Enterprise HR Policy Assistant"

    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")

    @property
    def admin_enabled(self) -> bool:
        """Admin endpoints only work once a real key has been set."""
        return self.admin_api_key not in ("", "change-me")

@lru_cache()
def get_settings() -> Settings:
    return Settings()
