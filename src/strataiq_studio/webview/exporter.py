import base64
import hashlib
import json
import math
from importlib import resources
from pathlib import Path
from typing import Any

from shapely.geometry import Point, Polygon

from strataiq_studio.geometry.compiler import CompiledScene
from strataiq_studio.geometry.lighting import LightingSpec
from strataiq_studio.geometry.viewer_config import ViewerExperienceConfig
from strataiq_studio.ingestion.spec_models import DrawingSpec, SpecWall
from strataiq_studio.models import HitlOverridePatch
from strataiq_studio.storage.atomic import atomic_write_bytes, atomic_write_text

WALKABLE_HTML_FILENAME = "walkable_showcase.html"
SCENE_GLB_FILENAME = "scene.glb"
RUNTIME_RESOURCE = "runtime.bundle.js"
MIN_COLLIDER_M = 0.05

STYLE = """
html,body{margin:0;height:100%;overflow:hidden;background:#e7e5e0;font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;color:#2b2a27}
canvas{position:fixed;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:crosshair}
.panel{position:fixed;background:rgba(250,248,243,.92);border:1px solid #d6cfc0;border-radius:14px;box-shadow:0 10px 30px rgba(60,50,30,.15)}
#welcome{left:50%;top:50%;transform:translate(-50%,-50%);padding:28px 32px;max-width:min(440px,88vw);text-align:left}
#welcome h1{margin:0 0 4px;font-size:26px;font-weight:600;letter-spacing:-.01em}
#welcome h2{margin:0 0 12px;font-size:13px;font-weight:500;letter-spacing:.12em;text-transform:uppercase;color:#8a7440}
#welcome p{margin:0 0 18px;line-height:1.5;font-size:15px;color:#4a463d}
button{font:inherit;cursor:pointer}
.primary{background:#2b2a27;color:#faf8f3;border:0;border-radius:999px;padding:10px 22px;font-size:14px}
.pill{background:rgba(250,248,243,.94);border:1px solid #d6cfc0;border-radius:999px;padding:7px 14px;font-size:13px;color:#2b2a27;white-space:nowrap}
.pill[aria-pressed=true]{background:#2b2a27;color:#faf8f3;border-color:#2b2a27}
.pill:hover{border-color:#9c7a3a}
#tour{position:fixed;left:12px;right:12px;bottom:14px;display:flex;gap:8px;overflow-x:auto;padding-bottom:2px;justify-content:center}
#floors{position:fixed;right:14px;top:14px;display:flex;flex-direction:column;gap:6px;max-height:70vh;overflow-y:auto}
#help{position:fixed;left:14px;top:14px;font-size:12px;padding:8px 12px;border-radius:999px;background:rgba(250,248,243,.9);border:1px solid #d6cfc0}
#units{position:fixed;left:14px;top:56px;display:flex;gap:6px;flex-wrap:wrap;max-width:50vw}
#quality{right:14px;bottom:64px;padding:6px 12px;font-size:11px;border-radius:999px;color:#5a6078}
#note{left:50%;transform:translateX(-50%);bottom:64px;padding:10px 16px;font-size:14px;max-width:min(560px,90vw);text-align:center}
#card{left:14px;bottom:64px;padding:14px 18px;max-width:min(320px,80vw);border-left:4px solid #9c7a3a}
#card strong{display:block;font-size:16px}
#card .code{font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:#8a7440}
#card p{margin:6px 0 0;font-size:13px;line-height:1.45}
[hidden]{display:none!important}
"""

BODY = """
<canvas id="view" aria-label="3D walkable model"></canvas>
<div id="help" role="status"></div>
<div id="units" aria-label="Residences"></div>
<div id="floors" class="panel" aria-label="Floors" hidden></div>
<div id="welcome" class="panel"></div>
<div id="card" class="panel" hidden></div>
<div id="note" class="panel" hidden></div>
<p id="quality" class="panel" hidden></p>
<nav id="tour" aria-label="Guided tour"></nav>
"""


def _door_spans(wall: SpecWall, spec: DrawingSpec) -> list[tuple[float, float]]:
    dx, dz = wall.end[0] - wall.start[0], wall.end[1] - wall.start[1]
    length = math.hypot(dx, dz)
    spans = []
    for opening in spec.openings:
        if opening.host_wall_id != wall.id or opening.kind != "DOOR":
            continue
        along = ((opening.position[0] - wall.start[0]) * dx + (opening.position[1] - wall.start[1]) * dz) / length
        spans.append((max(0.0, along - opening.width_m / 2), min(length, along + opening.width_m / 2)))
    return sorted(spans)


def walk_colliders(spec: DrawingSpec, storey_id: str) -> list[dict[str, float]]:
    """Wall segments the walker slides along on one storey; door spans are left open so rooms stay connected."""
    colliders: list[dict[str, float]] = []
    for wall in spec.walls:
        dx, dz = wall.end[0] - wall.start[0], wall.end[1] - wall.start[1]
        length = math.hypot(dx, dz)
        if wall.storey_id != storey_id or length < MIN_COLLIDER_M:
            continue
        ux, uz = dx / length, dz / length
        cursor = 0.0
        for lo, hi in [*_door_spans(wall, spec), (length, length)]:
            if lo - cursor > MIN_COLLIDER_M:
                colliders.append(
                    {
                        "x0": round(wall.start[0] + ux * cursor, 3),
                        "z0": round(wall.start[1] + uz * cursor, 3),
                        "x1": round(wall.start[0] + ux * lo, 3),
                        "z1": round(wall.start[1] + uz * lo, 3),
                        "t": wall.thickness_m,
                    }
                )
            cursor = max(cursor, hi)
    return colliders


def storey_bounds(spec: DrawingSpec, storey_id: str) -> dict[str, float]:
    points = [p for w in spec.walls if w.storey_id == storey_id for p in (w.start, w.end)]
    points += [p for r in spec.rooms if r.storey_id == storey_id for p in r.polygon]
    xs, zs = [p[0] for p in points], [p[1] for p in points]
    return {"min_x": min(xs), "min_z": min(zs), "max_x": max(xs), "max_z": max(zs)}


def _yaw_towards(origin: tuple[float, float], target: tuple[float, float]) -> float:
    return math.atan2(-(target[0] - origin[0]), -(target[1] - origin[1]))


def _stand_point(polygon: list[tuple[float, float]]) -> tuple[float, float]:
    shape = Polygon(polygon)
    centre = shape.centroid
    point = centre if shape.contains(centre) else shape.representative_point()
    return (float(point.x), float(point.y))


def _farthest_vertex(polygon: list[tuple[float, float]], origin: tuple[float, float]) -> tuple[float, float]:
    return max(polygon, key=lambda v: math.hypot(v[0] - origin[0], v[1] - origin[1]))


def tour_stops(spec: DrawingSpec, config: ViewerExperienceConfig) -> list[dict[str, Any]]:
    rooms = {room.id: room for room in spec.rooms}
    stops = []
    for stop in config.tour_stops:
        room = rooms.get(stop.room_id)
        if room is None:
            continue
        polygon = [(p[0], p[1]) for p in room.polygon]
        x, z = _stand_point(polygon)
        stops.append(
            {
                "id": stop.id,
                "label": stop.label,
                "narration": stop.narration,
                "floor": room.storey_id,
                "x": round(x, 3),
                "z": round(z, 3),
                "yaw": round(_yaw_towards((x, z), _farthest_vertex(polygon, (x, z))), 4),
            }
        )
    return stops


def _storey_at(spec: DrawingSpec, x: float, z: float) -> str | None:
    point = Point(x, z)
    return next((r.storey_id for r in spec.rooms if Polygon(r.polygon).contains(point)), None)


def _spawn(spec: DrawingSpec, patch: HitlOverridePatch, stops: list[dict[str, Any]]) -> dict[str, Any]:
    entry = spec.walkable_storeys()[0].id
    for waypoint in patch.camera_waypoints:
        x, _, z = waypoint.position_xyz
        storey = _storey_at(spec, x, z)
        if storey is not None:
            look = waypoint.look_at_xyz
            yaw = _yaw_towards((x, z), (look[0], look[2])) if (look[0], look[2]) != (x, z) else 0.0
            return {"x": x, "z": z, "yaw": round(yaw, 4), "floor": storey}
    if stops:
        return {key: stops[0][key] for key in ("x", "z", "yaw", "floor")}
    bounds = storey_bounds(spec, entry)
    centre = ((bounds["min_x"] + bounds["max_x"]) / 2, (bounds["min_z"] + bounds["max_z"]) / 2)
    return {"x": centre[0], "z": centre[1], "yaw": 0.0, "floor": entry}


def _safe_json(value: Any) -> str:  # noqa: ANN401
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e")


def _csp_hash(source: str) -> str:
    return "sha256-" + base64.b64encode(hashlib.sha256(source.encode("utf-8")).digest()).decode("ascii")


def runtime_source() -> str:
    return resources.files("strataiq_studio.webview").joinpath(RUNTIME_RESOURCE).read_text(encoding="utf-8")


def build_runtime_data(  # noqa: PLR0913, PLR0917
    spec: DrawingSpec,
    scene: CompiledScene,
    config: ViewerExperienceConfig,
    patch: HitlOverridePatch,
    lighting: LightingSpec,
    unit_codes: dict[str, dict[str, str]],
) -> dict[str, Any]:
    stops = tour_stops(spec, config)
    return {
        "glb_base64": base64.b64encode(scene.glb).decode("ascii"),
        "manifest": {"spawn": _spawn(spec, patch, stops)},
        "config": config.model_dump(mode="json"),
        "lighting": lighting.model_dump(mode="json"),
        "tour": stops,
        "floors": [
            {
                "id": storey.id,
                "label": storey.name,
                "elevation_m": storey.elevation_m,
                "node": scene.storey_nodes[storey.id],
                "colliders": walk_colliders(spec, storey.id),
                "bounds": storey_bounds(spec, storey.id),
            }
            for storey in spec.walkable_storeys()
        ],
        "unit_codes": unit_codes,
    }


def render_html(data: dict[str, Any], title: str) -> str:
    bundle = runtime_source().replace("</script", "<\\/script")
    csp = (
        "default-src 'none'; img-src data:; style-src '" + _csp_hash(STYLE) + "'; "
        "script-src '" + _csp_hash(bundle) + "'; connect-src 'none'; base-uri 'none'; form-action 'none'"
    )
    safe_title = "".join(ch for ch in title if ch.isalnum() or ch in " -_.")[:80] or "StrataIQ walkthrough"
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
        f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
        f"<title>{safe_title}</title><style>{STYLE}</style></head><body>{BODY}"
        f'<script type="application/json" id="strataiq-data">{_safe_json(data)}</script>'
        f"<script>{bundle}</script></body></html>\n"
    )


def export_walkable_showcase(  # noqa: PLR0913, PLR0917
    out_dir: Path,
    spec: DrawingSpec,
    scene: CompiledScene,
    config: ViewerExperienceConfig,
    patch: HitlOverridePatch,
    lighting: LightingSpec,
    unit_codes: dict[str, dict[str, str]],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    glb_path = out_dir / SCENE_GLB_FILENAME
    atomic_write_bytes(glb_path, scene.glb)
    html_path = out_dir / WALKABLE_HTML_FILENAME
    html = render_html(build_runtime_data(spec, scene, config, patch, lighting, unit_codes), config.welcome.title)
    atomic_write_text(html_path, html)
    return {"scene_glb": glb_path, "walkable_html": html_path}
