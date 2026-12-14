"""Mount into the EXISTING HF FastAPI app; do not create a second Space."""
from pathlib import Path
from fastapi.responses import FileResponse
from .pprint_training_routes import router

def mount_pprint_training(app):
    if getattr(app.state,'pprint_training_mounted',False):return
    app.include_router(router)
    @app.get('/pprint-training',include_in_schema=False)
    def pprint_training_page():
        return FileResponse(Path(__file__).with_name('pprint_training_ui.html'),media_type='text/html')
    app.state.pprint_training_mounted=True
