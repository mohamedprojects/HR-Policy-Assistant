# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes import router
from app.core.config import get_settings
from app.services.audit import init_db

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")
settings = get_settings()



@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- runs once when the server starts ----
    try:
        init_db()
        logger.info("Audit database ready")
    except Exception:
        logger.exception("Audit DB not available - the app will run without audit logging")

    if not settings.admin_enabled:
        logger.warning("ADMIN_API_KEY is not set - document upload and audit endpoints are disabled")

    yield
    # ---- runs once when the server stops (nothing to clean up yet) ----


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.include_router(router)


BASE_DIR = Path(__file__).resolve().parents[1]          # project root

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


@app.get("/", include_in_schema=False)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"app_name": settings.app_name})