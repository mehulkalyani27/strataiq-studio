import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from strataiq_studio.code_mode.sdk import StrataSceneSDK
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.storage.local_store import LocalArtifactStore

STYLE_FILENAME = "style_profile.json"
SEED_PERSONA = "tower_style_inheritance"
CAMERA_SEED_PERSONA = "playable_fallback"


class StyleBinding(BaseModel):
    target: str
    surface_class: str
    preset_id: str


class TowerStyleCanon(BaseModel):
    """The look chosen for a tower by its first template; later templates inherit it before any persona runs."""

    version: int = 1
    source_template_id: str
    material_bindings: list[StyleBinding] = Field(default_factory=list)
    lighting_rig: dict[str, Any] | None = None


def canon_from_patch(patch: HitlOverridePatch, template_id: str, version: int = 1) -> TowerStyleCanon | None:
    bindings = [
        StyleBinding(target=b.anchor.semantic_path or "", surface_class=b.surface_class, preset_id=b.preset_id)
        for b in patch.material_bindings
        if b.anchor.semantic_path
    ]
    rig = (
        patch.lighting_rig.model_dump(mode="json", exclude={"persona_id", "lineage_step_id"})
        if patch.lighting_rig
        else None
    )
    if not bindings and rig is None:
        return None
    return TowerStyleCanon(
        version=version, source_template_id=template_id, material_bindings=bindings, lighting_rig=rig
    )


class TowerStyleStore:
    def __init__(self, store: LocalArtifactStore) -> None:
        self._store = store

    def _path(self, tenant_id: str, tower_id: str) -> Path:
        return self._store.project_dir(tenant_id, tower_id) / STYLE_FILENAME

    def load(self, tenant_id: str, tower_id: str) -> TowerStyleCanon | None:
        path = self._path(tenant_id, tower_id)
        return TowerStyleCanon.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None

    def _save(self, tenant_id: str, tower_id: str, canon: TowerStyleCanon) -> None:
        path = self._path(tenant_id, tower_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(canon.model_dump(mode="json"), handle, indent=2, sort_keys=True)
        Path(temp).replace(path)

    def adopt_if_absent(
        self, tenant_id: str, tower_id: str, template_id: str, patch: HitlOverridePatch
    ) -> TowerStyleCanon | None:
        existing = self.load(tenant_id, tower_id)
        if existing is not None:
            return existing
        canon = canon_from_patch(patch, template_id)
        if canon is not None:
            self._save(tenant_id, tower_id, canon)
        return canon

    def refresh_from_human_patch(
        self, tenant_id: str, tower_id: str, template_id: str, human_patch: HitlOverridePatch
    ) -> bool:
        """Only the template that defined the canon may update it, so one floor's tweak cannot restyle the tower."""
        existing = self.load(tenant_id, tower_id)
        if existing is None or existing.source_template_id != template_id:
            return False
        updated = canon_from_patch(human_patch, template_id, existing.version + 1)
        if updated is None:
            return False
        self._save(tenant_id, tower_id, updated)
        return True


def seed_tower_style(sdk: StrataSceneSDK, style: dict[str, Any] | None, camera: dict[str, Any] | None) -> None:
    """Pre-apply the canon and the playable-first camera through the guarded SDK so the result is attributable."""
    if style:
        sdk.bind(SEED_PERSONA, "step-seed-style")
        for binding in style.get("material_bindings", []):
            sdk.assign_material(binding["target"], binding["surface_class"], binding["preset_id"])
        rig = style.get("lighting_rig")
        if rig:
            sdk.set_lighting(
                rig["hdri_preset"],
                rig["sun_elevation_deg"],
                rig["sun_azimuth_deg"],
                rig["room_light_kelvin"],
                rig["exposure"],
            )
    if camera:
        sdk.bind(CAMERA_SEED_PERSONA, "step-seed-camera")
        sdk.set_camera_tour(camera["spawn_xyz"], camera["waypoints"])


def enforce_tower_lighting(patch: HitlOverridePatch, style: dict[str, Any] | None) -> HitlOverridePatch:
    """One building has one sun: HDRI, azimuth and elevation always follow the canon; warmth and exposure stay free."""
    rig = patch.lighting_rig
    canon_rig = (style or {}).get("lighting_rig")
    if rig is None or not canon_rig:
        return patch
    forced = rig.model_copy(
        update={
            "hdri_preset": canon_rig["hdri_preset"],
            "sun_elevation_deg": canon_rig["sun_elevation_deg"],
            "sun_azimuth_deg": canon_rig["sun_azimuth_deg"],
        }
    )
    return patch.model_copy(update={"lighting_rig": forced})
