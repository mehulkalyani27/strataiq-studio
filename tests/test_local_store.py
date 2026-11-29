import os
from pathlib import Path

import pytest

from strataiq_studio.errors import StoragePathError
from strataiq_studio.storage.local_store import LocalArtifactStore


@pytest.fixture
def store(tmp_path: Path) -> LocalArtifactStore:
    return LocalArtifactStore(tmp_path / "storage")


def test_layout_and_deterministic_paths(store: LocalArtifactStore) -> None:
    store.ensure_layout()
    assert {p.name for p in store.root.iterdir()} == {"uploads", "bundles", "workspaces", "mlflow", "tenants", "memory"}
    root = store.root.resolve()
    assert store.upload_dir("t1", "p1") == root / "tenants/t1/projects/p1/uploads"
    assert store.bundle_dir("t1", "p1", "v2") == root / "tenants/t1/projects/p1/bundles/v2"
    assert store.workspace_dir("t1", "job-9") == root / "workspaces/t1/job-9"
    assert store.memory_dir("t1") == root / "memory/t1"


@pytest.mark.parametrize("bad", ["../x", "a/b", "", ".hidden", "a\0b", "x" * 200, "..", "a b"])
def test_ids_and_segments_reject_traversal(store: LocalArtifactStore, bad: str) -> None:
    with pytest.raises(StoragePathError):
        store.upload_dir(bad, "p1")
    with pytest.raises(StoragePathError):
        store.upload_dir("t1", bad)
    with pytest.raises(StoragePathError):
        store.bundle_dir("t1", "p1", bad)
    with pytest.raises(StoragePathError):
        store.read_upload("t1", "p1", bad)
    with pytest.raises(StoragePathError):
        store.write_bundle_file("t1", "p1", "v1", bad, b"x")


def test_reads_uploads_and_ignores_temp_files(store: LocalArtifactStore) -> None:
    directory = store.upload_dir("t1", "p1")
    directory.mkdir(parents=True)
    (directory / "plan.dxf").write_text("0\nSECTION")
    (directory / ".plan.dxf.tmp").write_text("partial")
    assert store.read_upload("t1", "p1", "plan.dxf").read_text() == "0\nSECTION"
    assert [p.name for p in store.list_uploads("t1", "p1")] == ["plan.dxf"]
    with pytest.raises(StoragePathError):
        store.read_upload("t1", "p1", "missing.dxf")
    assert store.list_uploads("t1", "other") == []


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_symlinks_cannot_escape_the_root(store: LocalArtifactStore, tmp_path: Path) -> None:
    secret = tmp_path / "secret.dxf"
    secret.write_text("outside")
    directory = store.upload_dir("t1", "p1")
    directory.mkdir(parents=True)
    (directory / "leak.dxf").symlink_to(secret)
    with pytest.raises(StoragePathError):
        store.read_upload("t1", "p1", "leak.dxf")
    (store.root / "tenants" / "t1" / "projects" / "p2").symlink_to(tmp_path)
    with pytest.raises(StoragePathError):
        store.bundle_dir("t1", "p2", "v1")


def test_bundle_writes_are_atomic_and_overwrite(store: LocalArtifactStore) -> None:
    target = store.write_bundle_file("t1", "p1", "v1", "manifest.json", b'{"a":1}')
    assert target.read_bytes() == b'{"a":1}'
    store.write_bundle_file("t1", "p1", "v1", "manifest.json", b'{"a":2}')
    assert target.read_bytes() == b'{"a":2}'
    assert [p.name for p in target.parent.iterdir()] == ["manifest.json"]


def test_publish_design_outputs_copies_patch_and_lineage(store: LocalArtifactStore, tmp_path: Path) -> None:
    job = tmp_path / "job"
    job.mkdir()
    (job / "hitl_override_patch.json").write_text("{}")
    (job / "lineage.json").write_text('{"l":1}')
    (job / "floorplan.json").write_text("{}")
    published = store.publish_design_outputs("t1", "p1", "v3", job)
    assert sorted(p.name for p in published) == ["hitl_override_patch.json", "lineage.json"]
    assert not (store.bundle_dir("t1", "p1", "v3") / "floorplan.json").exists()
    store.workspace_dir("t1", "j1").mkdir(parents=True)
    store.remove_workspace("t1", "j1")
    assert not store.workspace_dir("t1", "j1").exists()
