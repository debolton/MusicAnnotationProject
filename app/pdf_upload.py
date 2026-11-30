from __future__ import annotations

import io
from collections.abc import Iterator

import pymupdf
from fastapi import HTTPException
from PIL import Image


MAX_PDF_PAGES = 500
MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_RENDERED_PIXELS = 80_000_000
PDF_RENDER_ZOOM = 2.0


def _open_pdf(
    raw: bytes,
) -> pymupdf.Document:
    """
    Open and validate an uploaded PDF.

    The returned document is owned by the caller and must be closed.
    """
    if not raw:
        raise HTTPException(
            status_code=400,
            detail="PDF upload is empty.",
        )

    if len(raw) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail=f"PDF exceeds the {MAX_PDF_BYTES // (1024 * 1024)} MB upload limit.")
    try:
        document = pymupdf.open(
            stream=raw,
            filetype="pdf",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unreadable PDF upload: {exc}",
        ) from exc

    try:
        page_count = document.page_count

        if page_count < 1:
            raise HTTPException(
                status_code=400,
                detail="PDF contains no pages.",
            )

        if page_count > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=400,
                detail=(
                    "PDF has too many pages "
                    f"(maximum {MAX_PDF_PAGES})."
                ),
            )

        return document

    except Exception:
        document.close()
        raise


def pdf_page_count(
    raw: bytes,
) -> int:
    """
    Return the validated number of pages in a PDF.
    """
    document = _open_pdf(raw)

    try:
        return document.page_count
    finally:
        document.close()


def _render_page(
    document: pymupdf.Document,
    page_number: int,
) -> Image.Image:
    """
    Render one 1-based page from an already-open PDF.

    The returned PIL image is detached from the underlying PyMuPDF
    document and may therefore outlive it safely.
    """
    page_count = document.page_count

    if page_number < 1 or page_number > page_count:
        raise HTTPException(
            status_code=400,
            detail=(
                "PDF page must be between "
                f"1 and {page_count}."
            ),
        )

    try:
        page = document.load_page(
            page_number - 1
        )

        rect = page.rect
        rendered_width = max(1, int(round(rect.width * PDF_RENDER_ZOOM)))
        rendered_height = max(1, int(round(rect.height * PDF_RENDER_ZOOM)))
        if rendered_width * rendered_height > MAX_RENDERED_PIXELS:
            raise HTTPException(status_code=400, detail=f"Rendered PDF page {page_number} is too large: {rendered_width}x{rendered_height}.")
        matrix = pymupdf.Matrix(
            PDF_RENDER_ZOOM,
            PDF_RENDER_ZOOM,
        )

        pixmap = page.get_pixmap(
            matrix=matrix,
            alpha=False,
        )

        with Image.open(
            io.BytesIO(
                pixmap.tobytes("png")
            )
        ) as image:
            return image.convert("RGB").copy()

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not render PDF page "
                f"{page_number}: {exc}"
            ),
        ) from exc


def pdf_page_to_image(
    raw: bytes,
    page_number: int,
) -> Image.Image:
    """
    Render one 1-based PDF page to an RGB PIL image.

    Kept as the backwards-compatible single-page API.
    """
    document = _open_pdf(raw)

    try:
        return _render_page(
            document,
            page_number,
        )
    finally:
        document.close()


def iter_pdf_pages(
    raw: bytes,
) -> Iterator[
    tuple[int, Image.Image]
]:
    """
    Yield all pages from a validated PDF in source order.

    Each item is:

        (1-based page_number, RGB PIL image)

    The PDF is opened once for the complete iteration rather than
    reopened for every page.

    Consumers should process/persist each yielded image promptly
    rather than accumulating all images in memory.
    """
    document = _open_pdf(raw)

    try:
        page_count = document.page_count

        for page_number in range(
            1,
            page_count + 1,
        ):
            yield (
                page_number,
                _render_page(
                    document,
                    page_number,
                ),
            )

    finally:
        document.close()


def pdf_pages_to_images(
    raw: bytes,
) -> list[Image.Image]:
    """
    Convenience function returning every PDF page as RGB PIL images.

    Queue ingestion should normally use iter_pdf_pages() instead so
    rendered pages are not all retained in memory simultaneously.
    """
    return [
        image
        for _, image in iter_pdf_pages(raw)
    ]