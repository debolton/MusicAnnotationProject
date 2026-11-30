from __future__ import annotations

import importlib
import io
import zipfile

import pytest


def load_module():
    for name in ("app.upload_expand", "upload_expand"):
        try: return importlib.import_module(name)
        except Exception: pass
    pytest.skip("upload_expand module unavailable")


def test_zip_path_traversal_member_is_rejected():
    module = load_module()
    helper = getattr(module, "expand_zip", None) or getattr(module, "expand_zip_bytes", None)
    if helper is None: pytest.skip("No directly testable ZIP expansion helper")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../escape.png", b"not-an-image")
    with pytest.raises(Exception):
        helper(buffer.getvalue())


def test_upload_limits_are_defined():
    module = load_module()
    for name in ("MAX_ZIP_MEMBERS", "MAX_EXPANDED_PAGES"):
        assert getattr(module, name, 0) > 0
