import hashlib
import json

import pytest

from app.common import find_child_directory, sha256_file, write_json_atomic


def test_child_directory_lookup_does_not_construct_a_path_from_name(tmp_path):
    root = tmp_path / "work"
    child = root / "eval-1"
    child.mkdir(parents=True)

    assert find_child_directory(root, "eval-1") == child
    with pytest.raises(FileNotFoundError):
        find_child_directory(root, "../outside")


def test_atomic_json_write_does_not_follow_predictable_tmp_symlink(tmp_path):
    root = tmp_path / "work"
    root.mkdir(mode=0o700)
    target = root / "status.json"
    outside = tmp_path / "outside.json"
    outside.write_text("unchanged", encoding="utf-8")
    (root / "status.json.tmp").symlink_to(outside)

    write_json_atomic(target, {"state": "completed"}, root=root)

    assert json.loads(target.read_text(encoding="utf-8")) == {
        "state": "completed"
    }
    assert outside.read_text(encoding="utf-8") == "unchanged"


def test_atomic_json_write_rejects_paths_outside_root(tmp_path):
    root = tmp_path / "work"
    root.mkdir(mode=0o700)

    with pytest.raises(ValueError, match="outside the configured root"):
        write_json_atomic(tmp_path / "outside.json", {}, root=root)


def test_atomic_json_write_rejects_world_writable_root(tmp_path):
    root = tmp_path / "work"
    root.mkdir(mode=0o700)
    root.chmod(0o777)

    with pytest.raises(PermissionError, match="not group/world writable"):
        write_json_atomic(root / "status.json", {}, root=root)


def test_sha256_file_can_hash_external_configured_assets(tmp_path):
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"asset")

    assert sha256_file(asset) == hashlib.sha256(b"asset").hexdigest()
