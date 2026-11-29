import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Final

from strataiq_studio.errors import StoragePathError

ID_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
SEGMENT_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
LAYOUT_DIRS: Final[tuple[str, ...]] = ("uploads", "bundles", "workspaces", "mlflow", "tenants", "memory")

SCENE_GLB: Final = "scene.opt.glb"
LIGHTMAP_KTX2: Final = "lightmap.ktx2"
MANIFEST_JSON: Final = "manifest.json"
PATCH_JSON: Final = "hitl_override_patch.json"
LINEAGE_JSON: Final = "lineage.json"
DESIGN_OUTPUT_FILES: Final[tuple[str, ...]] = (PATCH_JSON, LINEAGE_JSON)


def _check(value: str, pattern: re.Pattern[str], kind: str) -> str:
    if not pattern.fullmatch(value) or ".." in value:
        raise StoragePathError(f"invalid {kind}: {value!r}")
    return value


class LocalArtifactStore:
    """Tenant-partitioned local store: `<root>/tenants/<tenant>/projects/<project>/{uploads,bundles/<version>}`."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def ensure_layout(self) -> None:
        for name in LAYOUT_DIRS:
            (self._root / name).mkdir(parents=True, exist_ok=True)

    def _confined(self, path: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(self._root.resolve()):
            raise StoragePathError(f"path escapes the storage root: {path}")
        return resolved

    def _project_dir(self, tenant_id: str, project_id: str) -> Path:
        return (
            self._root
            / "tenants"
            / _check(tenant_id, ID_PATTERN, "tenant id")
            / "projects"
            / _check(project_id, ID_PATTERN, "project id")
        )

    def project_dir(self, tenant_id: str, project_id: str) -> Path:
        return self._confined(self._project_dir(tenant_id, project_id))

    def upload_dir(self, tenant_id: str, project_id: str) -> Path:
        return self._confined(self._project_dir(tenant_id, project_id) / "uploads")

    def bundle_dir(self, tenant_id: str, project_id: str, version: str) -> Path:
        return self._confined(
            self._project_dir(tenant_id, project_id) / "bundles" / _check(version, SEGMENT_PATTERN, "version")
        )

    def workspace_dir(self, tenant_id: str, job_id: str) -> Path:
        path = (
            self._root
            / "workspaces"
            / _check(tenant_id, ID_PATTERN, "tenant id")
            / _check(job_id, SEGMENT_PATTERN, "job id")
        )
        return self._confined(path)

    def memory_dir(self, tenant_id: str) -> Path:
        return self._confined(self._root / "memory" / _check(tenant_id, ID_PATTERN, "tenant id"))

    def read_upload(self, tenant_id: str, project_id: str, filename: str) -> Path:
        path = self._confined(self.upload_dir(tenant_id, project_id) / _check(filename, SEGMENT_PATTERN, "filename"))
        if not path.is_file():
            raise StoragePathError(f"upload not found: {filename}")
        return path

    def list_uploads(self, tenant_id: str, project_id: str) -> list[Path]:
        directory = self.upload_dir(tenant_id, project_id)
        return (
            sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith("."))
            if directory.is_dir()
            else []
        )

    def write_bundle_file(self, tenant_id: str, project_id: str, version: str, filename: str, data: bytes) -> Path:
        directory = self.bundle_dir(tenant_id, project_id, version)
        directory.mkdir(parents=True, exist_ok=True)
        target = self._confined(directory / _check(filename, SEGMENT_PATTERN, "filename"))
        fd, temp_name = tempfile.mkstemp(dir=directory, prefix=f".{target.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            Path(temp_name).replace(target)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise
        return target

    def copy_into_bundle(
        self, tenant_id: str, project_id: str, version: str, source: Path, filename: str | None = None
    ) -> Path:
        return self.write_bundle_file(tenant_id, project_id, version, filename or source.name, source.read_bytes())

    def publish_design_outputs(self, tenant_id: str, project_id: str, version: str, job_dir: Path) -> list[Path]:
        return [
            self.copy_into_bundle(tenant_id, project_id, version, job_dir / name)
            for name in DESIGN_OUTPUT_FILES
            if (job_dir / name).is_file()
        ]

    def remove_workspace(self, tenant_id: str, job_id: str) -> None:
        shutil.rmtree(self.workspace_dir(tenant_id, job_id), ignore_errors=True)
