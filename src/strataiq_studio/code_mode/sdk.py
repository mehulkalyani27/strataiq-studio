import math
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import ValidationError
from shapely.geometry import Polygon

from strataiq_studio.code_mode import catalog, guardrails
from strataiq_studio.code_mode.results import GuardrailRejection
from strataiq_studio.errors import GuardrailViolationError
from strataiq_studio.geometry.plan import GeometryPlan, validate_geometry_plan
from strataiq_studio.geometry.viewer_config import AmbientMood, ViewerExperienceConfig, check_references
from strataiq_studio.ingestion.spec_models import DrawingSpec
from strataiq_studio.models import (
    CameraWaypoint,
    FloorPlan,
    HitlOverridePatch,
    LightingRig,
    MaterialBinding,
    MultiAnchorKey,
    StagingAsset,
)

MAX_CAMERA_WAYPOINTS = 20
SPAWN_WAYPOINT_ID = "spawn"
UNBOUND = "unbound"

READ_ONLY_METHODS = frozenset({"get_scene_summary", "list_materials", "list_staging_assets", "get_drawing"})
MUTATING_METHODS = frozenset(
    {
        "assign_material",
        "set_lighting",
        "place_asset",
        "set_camera_tour",
        "configure_geometry",
        "set_viewer_experience",
        "set_ambient_mood",
    }
)
SDK_METHODS = READ_ONLY_METHODS | MUTATING_METHODS

Result = dict[str, Any]


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise GuardrailViolationError("BAD_ARGUMENT", f"{name} must be a finite number.")
    return float(value)


class StrataSceneSDK:
    """The only object injected into the Code Mode sandbox; signatures map 1:1 to an edge isolate binding."""

    def __init__(
        self, floorplan: FloorPlan, patch: HitlOverridePatch | None = None, drawing: DrawingSpec | None = None
    ) -> None:
        self._floorplan = floorplan
        self._patch = patch or HitlOverridePatch()
        self._drawing = drawing
        self.geometry = GeometryPlan()
        self.ambient_mood: AmbientMood | None = None
        self.viewer_config: ViewerExperienceConfig | None = None
        self.persona_id = UNBOUND
        self.lineage_step_id = UNBOUND
        self.rejections: list[GuardrailRejection] = []
        self.call_log: list[tuple[str, str]] = []
        self.mutation_count = 0

    @property
    def patch(self) -> HitlOverridePatch:
        return self._patch

    def bind(self, persona_id: str, lineage_step_id: str) -> None:
        self.persona_id = persona_id
        self.lineage_step_id = lineage_step_id

    def calls_for(self, persona_id: str) -> int:
        return sum(1 for owner, _ in self.call_log if owner == persona_id)

    def rejections_for(self, persona_id: str) -> list[GuardrailRejection]:
        return [item for item in self.rejections if item.persona_id == persona_id]

    def _mutate(self, method: str, action: Callable[[], Result]) -> Result:
        self.call_log.append((self.persona_id, method))
        try:
            result = action()
        except GuardrailViolationError as error:
            return self._reject(method, error.reason, str(error))
        except (ValidationError, TypeError, ValueError) as error:
            return self._reject(method, "BAD_ARGUMENT", f"invalid arguments: {type(error).__name__}")
        self.mutation_count += 1
        return result

    def _reject(self, method: str, reason: str, message: str) -> Result:
        self.rejections.append(
            GuardrailRejection(
                reason=reason,
                message=message,
                persona_id=self.persona_id,
                lineage_step_id=self.lineage_step_id,
                method=method,
            )
        )
        return {"ok": False, "rejected": True, "reason": reason, "error": message}

    def get_scene_summary(self) -> Result:
        self.call_log.append((self.persona_id, "get_scene_summary"))
        xs: list[float] = []
        zs: list[float] = []
        levels: list[Result] = []
        for level in self._floorplan.levels:
            rooms: list[Result] = []
            for room in level.rooms:
                xs.extend(point[0] for point in room.polygon)
                zs.extend(point[1] for point in room.polygon)
                polygon = Polygon(room.polygon)
                min_x, min_z, max_x, max_z = polygon.bounds
                rooms.append(
                    {
                        "id": room.id,
                        "name": room.name,
                        "room_type": catalog.room_type_of(room.name),
                        "area_m2": round(polygon.area, 2),
                        "bounds_xz": [round(min_x, 2), round(min_z, 2), round(max_x, 2), round(max_z, 2)],
                    }
                )
            levels.append(
                {
                    "id": level.id,
                    "elevation": level.elevation,
                    "rooms": rooms,
                    "openings": [opening.model_dump(mode="json") for opening in level.openings],
                }
            )
        return {
            "levels": levels,
            "bounds_xz": [min(xs), min(zs), max(xs), max(zs)] if xs else None,
            "patch": {
                "material_bindings": len(self._patch.material_bindings),
                "staging_assets": len(self._patch.staging_assets),
                "camera_waypoints": len(self._patch.camera_waypoints),
                "has_lighting_rig": self._patch.lighting_rig is not None,
            },
        }

    def list_materials(self, category: str | None = None) -> list[Result]:
        self.call_log.append((self.persona_id, "list_materials"))
        return [
            {
                "preset_id": preset.preset_id,
                "category": preset.category,
                "allowed_surface_classes": sorted(preset.allowed_surface_classes),
            }
            for preset in catalog.list_presets(category)
        ]

    def list_staging_assets(self, room_type: str | None = None) -> list[Result]:
        self.call_log.append((self.persona_id, "list_staging_assets"))
        return [
            {
                "asset_id": asset.asset_id,
                "width_m": asset.width_m,
                "depth_m": asset.depth_m,
                "room_types": sorted(asset.room_types),
            }
            for asset in catalog.list_assets(room_type)
        ]

    def assign_material(self, target_id: str, surface_class: str, preset_id: str) -> Result:
        def action() -> Result:
            guardrails.validate_material_assignment(surface_class, preset_id)
            kept = [
                binding
                for binding in self._patch.material_bindings
                if not (binding.anchor.semantic_path == target_id and binding.surface_class == surface_class)
            ]
            kept.append(
                MaterialBinding(
                    anchor=MultiAnchorKey(semantic_path=str(target_id)),
                    surface_class=surface_class,
                    preset_id=preset_id,
                    persona_id=self.persona_id,
                    lineage_step_id=self.lineage_step_id,
                )
            )
            self._patch = self._patch.model_copy(update={"material_bindings": kept})
            return {"ok": True, "target_id": target_id, "preset_id": preset_id}

        return self._mutate("assign_material", action)

    def set_lighting(
        self,
        hdri_preset: str,
        sun_elevation_deg: float,
        sun_azimuth_deg: float,
        room_light_kelvin: int,
        exposure: float,
    ) -> Result:
        def action() -> Result:
            rig = LightingRig(
                hdri_preset=hdri_preset,
                sun_elevation_deg=_number(sun_elevation_deg, "sun_elevation_deg"),
                sun_azimuth_deg=_number(sun_azimuth_deg, "sun_azimuth_deg"),
                room_light_kelvin=int(_number(room_light_kelvin, "room_light_kelvin")),
                exposure=_number(exposure, "exposure"),
                persona_id=self.persona_id,
                lineage_step_id=self.lineage_step_id,
            )
            guardrails.validate_lighting_rig(rig)
            self._patch = self._patch.model_copy(update={"lighting_rig": rig})
            return {"ok": True}

        return self._mutate("set_lighting", action)

    def place_asset(self, room_id: str, asset_id: str, x: float, z: float, rotation_deg: float) -> Result:
        def action() -> Result:
            pos_x, pos_z, rotation = _number(x, "x"), _number(z, "z"), _number(rotation_deg, "rotation_deg")
            guardrails.validate_staging_placement(
                self._floorplan, room_id, asset_id, pos_x, pos_z, rotation, self._patch.staging_assets
            )
            asset = StagingAsset(
                room_id=room_id,
                asset_id=asset_id,
                position_xz=(pos_x, pos_z),
                rotation_deg=rotation,
                persona_id=self.persona_id,
                lineage_step_id=self.lineage_step_id,
            )
            self._patch = self._patch.model_copy(update={"staging_assets": [*self._patch.staging_assets, asset]})
            return {"ok": True, "staged_count": len(self._patch.staging_assets)}

        return self._mutate("place_asset", action)

    def set_camera_tour(self, spawn_xyz: Sequence[float], waypoints: Sequence[dict[str, Any]]) -> Result:
        def action() -> Result:
            if len(spawn_xyz) != 3 or len(waypoints) > MAX_CAMERA_WAYPOINTS:  # noqa: PLR2004
                raise GuardrailViolationError(
                    "BAD_ARGUMENT", f"spawn_xyz needs 3 numbers and at most {MAX_CAMERA_WAYPOINTS} waypoints."
                )
            spawn_point = (
                _number(spawn_xyz[0], "spawn_x"),
                _number(spawn_xyz[1], "spawn_y"),
                _number(spawn_xyz[2], "spawn_z"),
            )
            tags = {"persona_id": self.persona_id, "lineage_step_id": self.lineage_step_id}
            parsed = [CameraWaypoint.model_validate({**waypoint, **tags}) for waypoint in waypoints]
            guardrails.validate_camera_point(self._floorplan, spawn_point)
            for waypoint in parsed:
                guardrails.validate_camera_point(self._floorplan, waypoint.position_xyz)
            spawn = CameraWaypoint(
                id=SPAWN_WAYPOINT_ID, label="Spawn", position_xyz=spawn_point, look_at_xyz=spawn_point, **tags
            )
            self._patch = self._patch.model_copy(update={"camera_waypoints": [spawn, *parsed]})
            return {"ok": True, "waypoint_count": len(parsed)}

        return self._mutate("set_camera_tour", action)

    def get_drawing(self) -> Result:
        self.call_log.append((self.persona_id, "get_drawing"))
        spec = self._drawing
        if spec is None:
            return {"available": False}
        return {
            "available": True,
            "totals": spec.totals.model_dump(mode="json"),
            "wall_thickness_m": sorted({wall.thickness_m for wall in spec.walls}),
            "openings": [
                {"id": o.id, "kind": o.kind, "width_m": o.width_m, "host_wall_id": o.host_wall_id}
                for o in spec.openings
            ],
            "rooms": [{"id": r.id, "name": r.name, "area_sqm": r.area_sqm} for r in spec.rooms],
            "units": [{"id": u.id, "name": u.name, "area_sqm": u.area_sqm} for u in spec.units_detected],
            "annotations": [a.text for a in spec.annotations][:40],
            "geometry": self.geometry.model_dump(mode="json"),
        }

    def configure_geometry(
        self,
        wall_height_m: float,
        door_height_m: float,
        window_sill_m: float,
        window_head_m: float,
        ceiling_enabled: bool = True,
    ) -> Result:
        def action() -> Result:
            plan = GeometryPlan(
                wall_height_m=_number(wall_height_m, "wall_height_m"),
                door_height_m=_number(door_height_m, "door_height_m"),
                window_sill_m=_number(window_sill_m, "window_sill_m"),
                window_head_m=_number(window_head_m, "window_head_m"),
                ceiling_enabled=bool(ceiling_enabled),
            )
            validate_geometry_plan(plan)
            self.geometry = plan
            return {"ok": True}

        return self._mutate("configure_geometry", action)

    def set_viewer_experience(self, config: dict[str, Any]) -> Result:
        def action() -> Result:
            parsed = ViewerExperienceConfig.model_validate(config)
            room_ids = {room.id for level in self._floorplan.levels for room in level.rooms}
            unit_ids = {unit.id for unit in self._drawing.units_detected} if self._drawing else set()
            check_references(parsed, room_ids, unit_ids)
            self.viewer_config = parsed.model_copy(update={"ambient_mood": self.ambient_mood or parsed.ambient_mood})
            return {"ok": True, "tour_stops": len(parsed.tour_stops)}

        return self._mutate("set_viewer_experience", action)

    def set_ambient_mood(self, mood: str) -> Result:
        def action() -> Result:
            self.ambient_mood = AmbientMood(mood)
            if self.viewer_config is not None:
                self.viewer_config = self.viewer_config.model_copy(update={"ambient_mood": self.ambient_mood})
            return {"ok": True, "mood": self.ambient_mood.value}

        return self._mutate("set_ambient_mood", action)
