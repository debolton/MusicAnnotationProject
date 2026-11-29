import cv2
import numpy as np
from fastapi import HTTPException
from fastapi.responses import Response

from . import store


def binary_u8(mask):
    return np.where(mask, 255, 0).astype(np.uint8)


def require_image(value, name, expected_shape=None):
    if value is None:
        raise RuntimeError(f"Missing image result: {name}")
    value = np.asarray(value)
    if value.ndim != 2:
        raise RuntimeError(f"{name} must be two-dimensional; found {value.shape}")
    if expected_shape is not None and value.shape != expected_shape:
        raise RuntimeError(f"{name} shape mismatch: expected {expected_shape}, found {value.shape}")
    return value


def require_bool_mask(value, name, expected_shape):
    return require_image(value, name, expected_shape).astype(bool)


def write_png(path, image):
    image = np.asarray(image)
    if image.dtype == bool:
        image = binary_u8(image)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write image: {path}")


def png(image):
    image = np.asarray(image)
    if image.ndim not in (2, 3):
        raise RuntimeError(f"Invalid PNG shape: {image.shape}")
    if image.dtype != np.uint8:
        if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
            raise RuntimeError('PNG image contains invalid values')
        image = np.clip(image, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode('.png', np.ascontiguousarray(image))
    if not ok:
        raise RuntimeError('PNG encoding failed')
    return Response(encoded.tobytes(), media_type='image/png', headers={'Cache-Control':'no-store'})


def read_session_png(sid, filename, colour=False):
    flags = cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE
    image = cv2.imread(str(store.folder(sid)/filename), flags)
    if image is None:
        raise HTTPException(404, f"Session artefact not found: {filename}")
    return image


def overlay(gray, mask):
    gray = require_image(gray, 'overlay gray')
    mask = require_image(mask, 'overlay mask', gray.shape)
    base = cv2.cvtColor(np.clip(gray,0,255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    colour = base.copy(); colour[mask > 0] = (60,60,255)
    return cv2.addWeighted(base, .62, colour, .38, 0)
