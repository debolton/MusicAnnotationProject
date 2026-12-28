"""Mount the p_remove trainer page inside the existing FastAPI Space."""
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from .premove_routes import router

ROOT = Path(__file__).resolve().parents[2]
templates = Jinja2Templates(directory=str(ROOT / "app" / "templates"))


def mount_premove_training(app):
    if getattr(app.state, "premove_training_mounted", False):
        return
    app.include_router(router)

    @app.get("/premove-training", include_in_schema=False, response_class=HTMLResponse)
    def page(request: Request):
        return templates.TemplateResponse("premove_training_ui.html", {"request": request}, media_type="text/html")

    app.state.premove_training_mounted = True
