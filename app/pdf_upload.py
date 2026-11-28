import io

import fitz
from fastapi import HTTPException
from PIL import Image


MAX_PDF_PAGES = 500
PDF_RENDER_ZOOM = 2.0


def pdf_page_to_image(raw: bytes, page_number: int) -> Image.Image:
    """Render one 1-based PDF page to an RGB PIL image."""
    try:
        document = fitz.open(stream=raw, filetype="pdf")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unreadable PDF upload: {exc}",
        ) from exc

    try:
        page_count = document.page_count

        if page_count > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=400,
                detail=f"PDF has too many pages (maximum {MAX_PDF_PAGES}).",
            )

        if page_number < 1 or page_number > page_count:
            raise HTTPException(
                status_code=400,
                detail=f"PDF page must be between 1 and {page_count}.",
            )

        page = document.load_page(page_number - 1)
        matrix = fitz.Matrix(PDF_RENDER_ZOOM, PDF_RENDER_ZOOM)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        return Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
    finally:
        document.close()
