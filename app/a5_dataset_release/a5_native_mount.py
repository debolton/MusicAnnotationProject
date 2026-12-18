from pathlib import Path
from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from .a5_native_pipeline import router


def mount_a5_native(app):
    app.include_router(router)
    # Render Jinja includes rather than returning the template as a static file.
    root = Path(__file__).resolve().parents[2]
    templates = Jinja2Templates(directory=str(root / 'app' / 'templates'))

    @app.get('/a5-native', response_class=HTMLResponse, include_in_schema=False)
    def ui(request: Request):
        return templates.TemplateResponse('a5_native_ui.html', {'request': request})
