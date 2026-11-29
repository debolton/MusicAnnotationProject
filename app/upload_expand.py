from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
import zipfile

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageSequence

from .pdf_upload import iter_pdf_pages


SUPPORTED_IMAGES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}

SUPPORTED_ARCHIVE_MEMBERS = (
    SUPPORTED_IMAGES
    | {".pdf"}
)

MAX_ZIP_MEMBERS = 1000
MAX_EXPANDED_PAGES = 500


@dataclass(frozen=True)
class ExpandedPage:

    # One normalised page produced from an uploaded source.

    # page_index is assigned by iter_upload_pages() and is zero-based
    # across the complete upload.

    # source_page_number is one-based within the originating image/PDF.


    page_index: int
    gray: np.ndarray

    source_member: str | None
    source_page_number: int

    source_type: str


def _to_gray(
    image: Image.Image,
) -> np.ndarray:

    #Convert a PIL image into an independent contiguous uint8
    #greyscale array.

    value = np.asarray(
        image.convert("L"),
        dtype=np.uint8,
    ).copy()

    if value.ndim != 2:
        raise ValueError(
            "Expanded page must be a "
            "two-dimensional greyscale image; "
            f"found shape {value.shape}."
        )

    if value.size == 0:
        raise ValueError(
            "Expanded page is empty."
        )

    if (
        value.shape[0] < 1
        or value.shape[1] < 1
    ):
        raise ValueError(
            "Expanded page has invalid dimensions: "
            f"{value.shape}."
        )

    return np.ascontiguousarray(value)


def _iter_image_pages(
    raw: bytes,
    *,
    source_member: str | None = None,
) -> Iterator[
    tuple[int, np.ndarray]
]:
    
    # Yield one or more frames/pages from a supported raster image.

    # TIFF and other PIL-supported multi-frame images are therefore
    # naturally handled without loading every frame into the queue at
    # the same time.

    try:
        with Image.open(
            BytesIO(raw)
        ) as image:

            for page_number, frame in enumerate(
                ImageSequence.Iterator(image),
                start=1,
            ):
                yield (
                    page_number,
                    _to_gray(
                        frame.copy()
                    ),
               )

    except Exception as exc:
        location = (
            f"ZIP member {source_member!r}"
            if source_member
            else "uploaded image"
        )

        raise HTTPException(
            status_code=400,
            detail=(
                f"Unreadable {location}: {exc}"
            ),
        ) from exc


def _iter_pdf_pages(
    raw: bytes,
) -> Iterator[
    tuple[int, np.ndarray]
]:

    # Yield PDF pages as greyscale arrays.
    #
    # iter_pdf_pages() keeps the underlying PDF open once for the complete iteration.
    
    for page_number, image in iter_pdf_pages(
        raw
    ):
        yield (
            page_number,
            _to_gray(image),
        )


def _safe_zip_members(
    archive: zipfile.ZipFile,
) -> list[zipfile.ZipInfo]:
    
    # Return supported regular ZIP members in deterministic order.
    #
    # Directories, hidden/macOS metadata and unsupported file types are ignored.
    #
    # Members are ordered case-insensitively by archive path.

    members = [
        member
        for member in archive.infolist()
        if not member.is_dir()
    ]

    if len(members) > MAX_ZIP_MEMBERS:
        raise HTTPException(
            status_code=400,
            detail=(
                "ZIP contains too many members "
                f"(maximum {MAX_ZIP_MEMBERS})."
            ),
        )

    supported = []

    for member in members:
        path = PurePosixPath(
            member.filename
        )

        name = path.name

        if not name:
            continue

        # Ignore normal hidden/archive metadata.
        if name.startswith("."):
            continue

        if "__MACOSX" in path.parts:
            continue

        suffix = path.suffix.lower()

        if suffix not in SUPPORTED_ARCHIVE_MEMBERS:
            continue

        supported.append(member)

    supported.sort(
        key=lambda item: (
            item.filename.casefold(),
            item.filename,
        )
    )

    return supported


def _iter_zip_pages(
    raw: bytes,
) -> Iterator[
    tuple[
        str,
        str,
        int,
        np.ndarray,
    ]
]:

    # Yield pages contained in a ZIP.
    #
    #Each emitted tuple is:
    #
    #    (
    #        source_member,
    #        source_type,
    #        source_page_number,
    #        gray,
    #    )
    #
    # PDFs inside ZIPs may therefore contribute multiple queue pages.
    # Multi-frame image formats may do the same.

    try:
        archive = zipfile.ZipFile(
            BytesIO(raw)
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unreadable ZIP upload: {exc}"
            ),
        ) from exc

    try:
        members = _safe_zip_members(
            archive
        )

        if not members:
            raise HTTPException(
                status_code=400,
                detail=(
                    "ZIP contains no supported "
                    "images or PDFs."
                ),
            )

        for member in members:
            suffix = PurePosixPath(
                member.filename
            ).suffix.lower()

            try:
                payload = archive.read(
                    member
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Could not read ZIP member "
                        f"{member.filename!r}: {exc}"
                    ),
                ) from exc

            if not payload:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "ZIP member is empty: "
                        f"{member.filename!r}"
                    ),
                )

            if suffix == ".pdf":
                try:
                    for (
                        page_number,
                        gray,
                    ) in _iter_pdf_pages(
                        payload
                    ):
                        yield (
                            member.filename,
                            "pdf",
                            page_number,
                            gray,
                        )
                except HTTPException as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "Unreadable PDF ZIP member "
                            f"{member.filename!r}: "
                            f"{exc.detail}"
                        ),
                    ) from exc

            else:
                for (
                    page_number,
                    gray,
                ) in _iter_image_pages(
                    payload,
                    source_member=(
                        member.filename
                    ),
                ):
                    yield (
                        member.filename,
                        "image",
                        page_number,
                        gray,
                    )

    finally:
        archive.close()


def _detect_upload_type(
    filename: str,
    content_type: str,
) -> str:
    
    # Determine the outer upload container type.
    #
    # Filename extension is preferred because browser MIME types can be generic or absent.
    
    name = (
        filename
        or "upload"
    ).lower()

    content_type = (
        content_type
        or ""
    ).lower()

    if (
        name.endswith(".zip")
        or content_type
        in {
            "application/zip",
            "application/x-zip-compressed",
        }
    ):
        return "zip"

    if (
        name.endswith(".pdf")
        or content_type
        == "application/pdf"
    ):
        return "pdf"

    return "image"


def iter_upload_pages(
    raw: bytes,
    filename: str,
    content_type: str = "",
) -> Iterator[ExpandedPage]:
    
    # Expand an uploaded image, PDF or ZIP into an ordered stream of greyscale pages.
    #
    # Nothing here runs YOLO or correction. This layer only establishes the ordered source-page queue.
    #
    # Global page_index is zero-based.
    #
    # source_page_number is one-based within the originating source member.
    # 
    # Raises HTTP 400 for invalid input rather than silently truncating an upload.
    
    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Upload is empty.",
        )

    upload_type = _detect_upload_type(
        filename,
        content_type,
    )

    emitted = 0

    if upload_type == "pdf":

        for (
            source_page_number,
            gray,
        ) in _iter_pdf_pages(raw):

            if emitted >= MAX_EXPANDED_PAGES:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Upload expands to too many pages "
                        f"(maximum {MAX_EXPANDED_PAGES})."
                    ),
                )

            yield ExpandedPage(
                page_index=emitted,
                gray=gray,
                source_member=None,
                source_page_number=(
                    source_page_number
                ),
                source_type="pdf",
            )

            emitted += 1

    elif upload_type == "zip":

        for (
            source_member,
            source_type,
            source_page_number,
            gray,
        ) in _iter_zip_pages(raw):

            if emitted >= MAX_EXPANDED_PAGES:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Upload expands to too many pages "
                        f"(maximum {MAX_EXPANDED_PAGES})."
                    ),
                )

            yield ExpandedPage(
                page_index=emitted,
                gray=gray,
                source_member=source_member,
                source_page_number=(
                    source_page_number
                ),
                source_type=source_type,
            )

            emitted += 1

    else:

        for (
            source_page_number,
            gray,
        ) in _iter_image_pages(raw):

            if emitted >= MAX_EXPANDED_PAGES:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Upload expands to too many pages "
                        f"(maximum {MAX_EXPANDED_PAGES})."
                    ),
                )

            yield ExpandedPage(
                page_index=emitted,
                gray=gray,
                source_member=None,
                source_page_number=(
                    source_page_number
                ),
                source_type="image",
            )

            emitted += 1

    if emitted == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "Upload did not contain any "
                "processable pages."
            ),
        )


def expand_upload(
    raw: bytes,
    filename: str,
    content_type: str = "",
) -> list[ExpandedPage]:
    
    # Compatibility wrapper returning all expanded pages as a list.

    # New queue-oriented code should use iter_upload_pages() directly.
    
    return list(
        iter_upload_pages(
            raw=raw,
            filename=filename,
            content_type=content_type,
        )
    )