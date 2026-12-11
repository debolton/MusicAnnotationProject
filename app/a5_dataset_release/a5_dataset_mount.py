"""Add to your HF FastAPI main.py after app creation:
from app.a5_dataset_release.a5_dataset_mount import mount_a5_dataset
mount_a5_dataset(app)
"""
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .a5_release_service import router

def mount_a5_dataset(app):
    base=Path(__file__).resolve().parent
    app.include_router(router)
    app.mount('/a5-dataset/static',StaticFiles(directory=str(base)),name='a5-dataset-static')
    @app.get('/a5-dataset',include_in_schema=False)
    def a5_dataset_ui():return FileResponse(base/'a5_dataset_release.html',media_type='text/html')
