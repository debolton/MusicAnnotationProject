from pathlib import Path
from fastapi.responses import FileResponse
from .a5_ingestor_release_adapter import router

def mount_a5_ingestor(app):
    app.include_router(router)
    @app.get('/a5-ingestor',include_in_schema=False)
    def ui():return FileResponse(Path(__file__).with_name('a5_ingestor_ui.html'))
