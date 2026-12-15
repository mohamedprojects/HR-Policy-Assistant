# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
from langchain_google_genai import ChatGoogleGenerativeAI
from app.core.config import get_settings

settings = get_settings()
_llm =  None

def get_llm():
    """Return a ChatGoogleGenerativeAI instance."""
    global _llm
    if _llm is None:
        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing in .env")
        _llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0,
            max_retries=3,
        )
    return _llm
