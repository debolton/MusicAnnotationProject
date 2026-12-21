"""Mount the trainer inside the existing FastAPI Space."""
from pathlib import Path
from fastapi import Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from .pprint_training_routes import router


ROOT = Path(__file__).resolve().parents[2]

templates = Jinja2Templates(
    directory=str(ROOT / "app" / "templates")
)


def mount_pprint_training(app):
    if getattr(app.state,'pprint_training_mounted',False):return
    app.include_router(router)
    root=Path(__file__).resolve().parent
    @app.get('/pprint-training',include_in_schema=False, response_class=HTMLResponse)
    def page(request: Request):return templates.TemplateResponse('pprint_training_ui.html', {"request": request}, media_type='text/html')
#    @app.get('/pprint-training/assets/pprint_training.css',include_in_schema=False)
#    def css():return FileResponse(root/'pprint_training.css',media_type='text/css')
#    @app.get('/static/pprint-training/pprint_training.js',include_in_schema=False)
#    def js():return FileResponse(root/'pprint_training.js',media_type='application/javascript')
#    @app.get('/pprint-training/assets/pprint_assessment_v82f.js',include_in_schema=False)
#    def js():return FileResponse(root/'pprint_assessment_v82f.js',media_type='application/javascript')

    app.state.pprint_training_mounted=True


