from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps


def clean_pdf_filename(source_filename: str) -> str:
    """Return a safe output filename with the _CLEAN suffix."""
    name = Path(source_filename or "cleaned_pages").name
    stem = Path(name).stem.strip() or "cleaned_pages"
    return f"{stem}_CLEAN.pdf"


def _pdf_ready_image(path: Path) -> Image.Image:
    if not Path(path).is_file():
        raise RuntimeError(f"Clean-page image is missing: {path}")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in {"RGBA", "LA"}:
            background = Image.new("RGB", image.size, "white")
            alpha = image.getchannel("A")
            background.paste(image.convert("RGB"), mask=alpha)
            return background
        if image.mode != "RGB":
            return image.convert("RGB")
        return image.copy()


def build_clean_pdf(image_paths: Iterable[Path], output_path: Path) -> Path:
    """Build one PDF in input order without forcing pages to A4/Letter."""
    paths = [Path(path) for path in image_paths]
    if not paths:
        raise RuntimeError("No approved corrected pages were supplied for PDF creation.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    images = [_pdf_ready_image(path) for path in paths]
    try:
        first, rest = images[0], images[1:]
        first.save(
            temporary,
            "PDF",
            save_all=True,
            append_images=rest,
            resolution=300.0,
        )
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("Clean PDF was not created correctly.")
        temporary.replace(output_path)
    finally:
        for image in images:
            image.close()
        temporary.unlink(missing_ok=True)
    return output_path
