import argparse
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError
from shapely.geometry import Polygon

from strataiq_studio.constants import (
    FLOORPLAN_FILENAME,
    GUARDRAIL_REJECTION_PREFIX,
    HITL_PATCH_FILENAME,
    JOB_DIR_ENV_VAR,
)
from strataiq_studio.contracts import validate_against_contract
from strataiq_studio.errors import GuardrailViolationError, PipelineError
from strataiq_studio.mcp_server import catalog, guardrails
from strataiq_studio.models import (
    CameraWaypoint,
    FloorPlan,
    HitlOverridePatch,
    LightingRig,
    MaterialBinding,
    MultiAnchorKey,
    StagingAsset,
)

SERVER_NAME = "strataiq-studio-art-director"
MAX_CAMERA_WAYPOINTS = 20
SPAWN_WAYPOINT_ID = "spawn"
Result = dict[str, Any]


def _rejection(error: PipelineError) -> Result:
    return {"ok": False, "error": f"{GUARDRAIL_REJECTION_PREFIX}: {error}"}


class ArtDirectorService:
    def __init__(self, workspace: Path) -> None:
        self._floorplan_path = workspace / FLOORPLAN_FILENAME
        self._patch_path = workspace / HITL_PATCH_FILENAME
        self._workspace = workspace

    def _load_floorplan(self) -> FloorPlan:
        raw = json.loads(self._floorplan_path.read_text(encoding="utf-8"))
        validate_against_contract("floorplan", raw)
        return FloorPlan.model_validate(raw)

    def _load_patch(self) -> HitlOverridePatch:
        if not self._patch_path.exists():
            return HitlOverridePatch()
        return HitlOverridePatch.model_validate_json(self._patch_path.read_text(encoding="utf-8"))

    def _save_patch(self, patch: HitlOverridePatch) -> None:
        payload = patch.model_dump(mode="json")
        validate_against_contract("hitl_override_patch", payload)
        fd, tmp_name = tempfile.mkstemp(dir=self._workspace, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            Path(tmp_name).replace(self._patch_path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def inspect_scene_summary(self) -> Result:
        floorplan = self._load_floorplan()
        xs: list[float] = []
        zs: list[float] = []
        levels: list[Result] = []
        for level in floorplan.levels:
            points = [p for room in level.rooms for p in room.polygon]
            xs.extend(p[0] for p in points)
            zs.extend(p[1] for p in points)
            levels.append(
                {
                    "id": level.id,
                    "elevation": level.elevation,
                    "rooms": [
                        {"id": room.id, "name": room.name, "area_m2": round(Polygon(room.polygon).area, 2)}
                        for room in level.rooms
                    ],
                    "openings": [o.model_dump(mode="json") for o in level.openings],
                }
            )
        bounds = {"min_xz": [min(xs), min(zs)], "max_xz": [max(xs), max(zs)]} if xs else None
        return {"ok": True, "levels": levels, "bounds": bounds, "patch": self._load_patch().model_dump(mode="json")}

    def list_material_presets(self, category: str | None = None) -> Result:
        return {
            "ok": True,
            "presets": [
                {
                    "preset_id": p.preset_id,
                    "category": p.category,
                    "allowed_surface_classes": sorted(p.allowed_surface_classes),
                }
                for p in catalog.list_presets(category)
            ],
            "staging_assets": [
                {"asset_id": a.asset_id, "width_m": a.width_m, "depth_m": a.depth_m} for a in catalog.STAGING_ASSETS
            ],
            "hdri_presets": list(catalog.HDRI_PRESETS),
        }

    def assign_material_preset(self, target_id: str, surface_class: str, preset_id: str) -> Result:
        try:
            guardrails.validate_material_assignment(surface_class, preset_id)
        except GuardrailViolationError as error:
            return _rejection(error)
        patch = self._load_patch()
        kept = [
            b
            for b in patch.material_bindings
            if not (b.anchor.semantic_path == target_id and b.surface_class == surface_class)
        ]
        kept.append(
            MaterialBinding(
                anchor=MultiAnchorKey(semantic_path=target_id), surface_class=surface_class, preset_id=preset_id
            )
        )
        self._save_patch(patch.model_copy(update={"material_bindings": kept}))
        return {"ok": True, "target_id": target_id, "preset_id": preset_id}

    def configure_lighting_rig(
        self,
        hdri_preset: str,
        sun_elevation_deg: float,
        sun_azimuth_deg: float,
        room_light_kelvin: int,
        exposure: float,
    ) -> Result:
        rig = LightingRig(
            hdri_preset=hdri_preset,
            sun_elevation_deg=sun_elevation_deg,
            sun_azimuth_deg=sun_azimuth_deg,
            room_light_kelvin=room_light_kelvin,
            exposure=exposure,
        )
        try:
            guardrails.validate_lighting_rig(rig)
        except GuardrailViolationError as error:
            return _rejection(error)
        self._save_patch(self._load_patch().model_copy(update={"lighting_rig": rig}))
        return {"ok": True}

    def place_staging_asset(self, room_id: str, asset_id: str, x: float, z: float, rotation_deg: float) -> Result:
        patch = self._load_patch()
        try:
            guardrails.validate_staging_placement(
                self._load_floorplan(), room_id, asset_id, x, z, rotation_deg, patch.staging_assets
            )
        except GuardrailViolationError as error:
            return _rejection(error)
        asset = StagingAsset(room_id=room_id, asset_id=asset_id, position_xz=(x, z), rotation_deg=rotation_deg)
        self._save_patch(patch.model_copy(update={"staging_assets": [*patch.staging_assets, asset]}))
        return {"ok": True, "staged_count": len(patch.staging_assets) + 1}

    def set_camera_waypoints(self, spawn_xyz: Sequence[float], waypoints: Sequence[dict[str, Any]]) -> Result:
        if len(spawn_xyz) != 3 or len(waypoints) > MAX_CAMERA_WAYPOINTS:  # noqa: PLR2004
            return {
                "ok": False,
                "error": f"{GUARDRAIL_REJECTION_PREFIX}: spawn_xyz needs 3 numbers and at most "
                f"{MAX_CAMERA_WAYPOINTS} waypoints are allowed.",
            }
        spawn_point = (spawn_xyz[0], spawn_xyz[1], spawn_xyz[2])
        try:
            parsed = [CameraWaypoint.model_validate(w) for w in waypoints]
            floorplan = self._load_floorplan()
            guardrails.validate_camera_point(floorplan, spawn_point)
            for waypoint in parsed:
                guardrails.validate_camera_point(floorplan, waypoint.position_xyz)
        except ValidationError as error:
            return {
                "ok": False,
                "error": f"{GUARDRAIL_REJECTION_PREFIX}: invalid waypoint: {error.error_count()} error(s)",
            }
        except GuardrailViolationError as error:
            return _rejection(error)
        spawn = CameraWaypoint(
            id=SPAWN_WAYPOINT_ID, label="Spawn", position_xyz=spawn_point, look_at_xyz=spawn_point
        )
        self._save_patch(self._load_patch().model_copy(update={"camera_waypoints": [spawn, *parsed]}))
        return {"ok": True, "waypoint_count": len(parsed)}

    def render_preview_snapshot(self, camera_xyz: Sequence[float], look_at_xyz: Sequence[float]) -> Result:
        if len(camera_xyz) != 3 or len(look_at_xyz) != 3:  # noqa: PLR2004
            return {"ok": False, "error": f"{GUARDRAIL_REJECTION_PREFIX}: camera_xyz and look_at_xyz need 3 numbers."}
        return {
            "ok": True,
            "status": "NOT_IMPLEMENTED",
            "image_path": str(self._workspace / "previews" / "preview.png"),
            "camera_xyz": list(camera_xyz),
            "look_at_xyz": list(look_at_xyz),
        }


def build_server(workspace: Path, host: str = "127.0.0.1", port: int = 8765) -> FastMCP:
    service = ArtDirectorService(workspace)
    mcp = FastMCP(SERVER_NAME, host=host, port=port)

    @mcp.tool()
    def inspect_scene_summary() -> Result:
        """Rooms, areas, bounds, openings and the current override patch."""
        return service.inspect_scene_summary()

    @mcp.tool()
    def list_material_presets(category: str | None = None) -> Result:
        """Curated material presets with valid surface classes, plus staging assets and HDRI presets."""
        return service.list_material_presets(category)

    @mcp.tool()
    def assign_material_preset(target_id: str, surface_class: str, preset_id: str) -> Result:
        """Bind a material preset to a surface; rejected if it violates the IFC ontology."""
        return service.assign_material_preset(target_id, surface_class, preset_id)

    @mcp.tool()
    def configure_lighting_rig(
        hdri_preset: str, sun_elevation_deg: float, sun_azimuth_deg: float, room_light_kelvin: int, exposure: float
    ) -> Result:
        """Set the baked-lighting rig within safe ranges."""
        return service.configure_lighting_rig(
            hdri_preset, sun_elevation_deg, sun_azimuth_deg, room_light_kelvin, exposure
        )

    @mcp.tool()
    def place_staging_asset(room_id: str, asset_id: str, x: float, z: float, rotation_deg: float) -> Result:
        """Place a catalog asset (x, z in meters) if it stays inside the room and clear of walls and doors."""
        return service.place_staging_asset(room_id, asset_id, x, z, rotation_deg)

    @mcp.tool()
    def set_camera_waypoints(spawn_xyz: list[float], waypoints: list[dict[str, Any]]) -> Result:
        """Set the spawn point and tour waypoints ({id, label, position_xyz, look_at_xyz})."""
        return service.set_camera_waypoints(spawn_xyz, waypoints)

    @mcp.tool()
    def render_preview_snapshot(camera_xyz: list[float], look_at_xyz: list[float]) -> Result:
        """Request a low-sample preview image (stub until headless Blender preview is wired)."""
        return service.render_preview_snapshot(camera_xyz, look_at_xyz)

    return mcp


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="strataiq-studio-art-director")
    parser.add_argument("--workspace", type=Path, default=None)
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args(argv)


def resolve_workspace(cli_value: Path | None) -> Path:
    raw = cli_value or (Path(os.environ[JOB_DIR_ENV_VAR]) if os.environ.get(JOB_DIR_ENV_VAR) else None)
    if raw is None or not (raw / FLOORPLAN_FILENAME).is_file():
        raise SystemExit(f"Provide --workspace or set {JOB_DIR_ENV_VAR} to a job dir containing {FLOORPLAN_FILENAME}")
    return raw


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    server = build_server(resolve_workspace(args.workspace), args.host, args.port)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
