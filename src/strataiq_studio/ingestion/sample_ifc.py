import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.api
import numpy as np

Point2 = tuple[float, float]
STOREY_HEIGHT_M = 3.2
WALL_HEIGHT_M = 3.0
WALL_THICKNESS_M = 0.2
SLAB_THICKNESS_M = 0.2
DOOR_WIDTH_M = 0.9
DOOR_HEIGHT_M = 2.1
WINDOW_WIDTH_M = 1.2
WINDOW_HEIGHT_M = 1.2
WINDOW_SILL_M = 0.9
WIDTH_M = 10.0
DEPTH_M = 8.0
PARTITION_X_M = 6.0


@dataclass
class _Ctx:
    model: Any
    body: Any
    origin: Point2
    unit_scale: float

    def project_length(self, metres: float) -> float:
        return metres / self.unit_scale


def _placement(x: float, y: float, z: float, angle: float = 0.0) -> np.ndarray:
    matrix = np.eye(4)
    matrix[0, 0], matrix[0, 1] = math.cos(angle), -math.sin(angle)
    matrix[1, 0], matrix[1, 1] = math.sin(angle), math.cos(angle)
    matrix[:3, 3] = (x, y, z)
    return matrix


def _run(usecase: str, **kwargs: Any) -> Any:  # noqa: ANN401
    return ifcopenshell.api.run(usecase, **kwargs)


def _element(ctx: _Ctx, ifc_class: str, name: str, storey: Any, matrix: np.ndarray, representation: Any) -> Any:  # noqa: ANN401, PLR0913, PLR0917
    element = _run("root.create_entity", file=ctx.model, ifc_class=ifc_class, name=name)
    _run("geometry.edit_object_placement", file=ctx.model, product=element, matrix=matrix)
    _run("geometry.assign_representation", file=ctx.model, product=element, representation=representation)
    _run("spatial.assign_container", file=ctx.model, products=[element], relating_structure=storey)
    return element


def _qto(ctx: _Ctx, element: Any, name: str, values: dict[str, float]) -> None:  # noqa: ANN401
    qto = _run("pset.add_qto", file=ctx.model, product=element, name=name)
    _run("pset.edit_qto", file=ctx.model, qto=qto, properties=values)


def _pset(ctx: _Ctx, element: Any, name: str, values: dict[str, Any]) -> None:  # noqa: ANN401
    pset = _run("pset.add_pset", file=ctx.model, product=element, name=name)
    _run("pset.edit_pset", file=ctx.model, pset=pset, properties=values)


def _wall(ctx: _Ctx, storey: Any, elevation: float, start: Point2, end: Point2, name: str) -> Any:  # noqa: ANN401, PLR0913, PLR0917
    length = math.dist(start, end)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    representation = _run(
        "geometry.add_wall_representation",
        file=ctx.model,
        context=ctx.body,
        length=length,
        height=WALL_HEIGHT_M,
        thickness=WALL_THICKNESS_M,
        offset=-WALL_THICKNESS_M / 2,
    )
    x, y = ctx.origin[0] + start[0], ctx.origin[1] + start[1]
    wall = _element(ctx, "IfcWall", name, storey, _placement(x, y, elevation, angle), representation)
    lengths = {"Length": length, "Width": WALL_THICKNESS_M, "Height": WALL_HEIGHT_M}
    _qto(ctx, wall, "Qto_WallBaseQuantities", {k: ctx.project_length(v) for k, v in lengths.items()})
    _pset(ctx, wall, "Pset_WallCommon", {"IsExternal": name.startswith("Exterior"), "FireRating": "REI60"})
    return wall


def _fill(  # noqa: PLR0913, PLR0917
    ctx: _Ctx,
    storey: Any,  # noqa: ANN401
    elevation: float,
    wall: Any,  # noqa: ANN401
    along: tuple[Point2, Point2, float],
    kind: str,
    name: str,  # noqa: ANN401
) -> None:
    (start, end, offset) = along
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    direction = ((end[0] - start[0]) / math.dist(start, end), (end[1] - start[1]) / math.dist(start, end))
    width, height, sill = (
        (DOOR_WIDTH_M, DOOR_HEIGHT_M, 0.0) if kind == "IfcDoor" else (WINDOW_WIDTH_M, WINDOW_HEIGHT_M, WINDOW_SILL_M)
    )
    corner = (
        ctx.origin[0] + start[0] + direction[0] * (offset - width / 2),
        ctx.origin[1] + start[1] + direction[1] * (offset - width / 2),
    )
    void = _run(
        "geometry.add_wall_representation",
        file=ctx.model,
        context=ctx.body,
        length=width,
        height=height,
        thickness=WALL_THICKNESS_M * 2,
        offset=-WALL_THICKNESS_M,
    )
    opening = _run("root.create_entity", file=ctx.model, ifc_class="IfcOpeningElement", name=f"{name} opening")
    _run(
        "geometry.edit_object_placement",
        file=ctx.model,
        product=opening,
        matrix=_placement(*corner, elevation + sill, angle),
    )
    _run("geometry.assign_representation", file=ctx.model, product=opening, representation=void)
    _run("feature.add_feature", file=ctx.model, feature=opening, element=wall)
    if kind == "IfcDoor":
        body = _run(
            "geometry.add_door_representation",
            file=ctx.model,
            context=ctx.body,
            overall_height=ctx.project_length(height),
            overall_width=ctx.project_length(width),
            unit_scale=ctx.unit_scale,
        )
    else:
        body = _run(
            "geometry.add_window_representation",
            file=ctx.model,
            context=ctx.body,
            overall_height=ctx.project_length(height),
            overall_width=ctx.project_length(width),
            unit_scale=ctx.unit_scale,
        )
    filling = _element(ctx, kind, name, storey, _placement(*corner, elevation + sill, angle), body)
    filling.OverallWidth, filling.OverallHeight = ctx.project_length(width), ctx.project_length(height)
    _run("feature.add_filling", file=ctx.model, opening=opening, element=filling)


def _slab(ctx: _Ctx, storey: Any, elevation: float, polyline: list[Point2], name: str, kind: str) -> None:  # noqa: ANN401, PLR0913, PLR0917
    representation = _run(
        "geometry.add_slab_representation", file=ctx.model, context=ctx.body, depth=SLAB_THICKNESS_M, polyline=polyline
    )
    slab = _element(
        ctx,
        "IfcSlab",
        name,
        storey,
        _placement(ctx.origin[0], ctx.origin[1], elevation - SLAB_THICKNESS_M),
        representation,
    )
    slab.PredefinedType = kind
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(polyline, polyline[1:] + polyline[:1], strict=True))) / 2
    _qto(ctx, slab, "Qto_SlabBaseQuantities", {"Width": ctx.project_length(SLAB_THICKNESS_M), "NetArea": area})


def _space(ctx: _Ctx, storey: Any, elevation: float, polyline: list[Point2], names: tuple[str, str]) -> None:  # noqa: ANN401, PLR0913, PLR0917
    representation = _run(
        "geometry.add_slab_representation", file=ctx.model, context=ctx.body, depth=WALL_HEIGHT_M, polyline=polyline
    )
    space = _run("root.create_entity", file=ctx.model, ifc_class="IfcSpace", name=names[0])
    space.LongName = names[1]
    _run("geometry.edit_object_placement", file=ctx.model, product=space, matrix=_placement(*ctx.origin, elevation))
    _run("geometry.assign_representation", file=ctx.model, product=space, representation=representation)
    _run("aggregate.assign_object", file=ctx.model, products=[space], relating_object=storey)
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(polyline, polyline[1:] + polyline[:1], strict=True))) / 2
    _qto(ctx, space, "Qto_SpaceBaseQuantities", {"NetFloorArea": area, "Height": ctx.project_length(WALL_HEIGHT_M)})
    _pset(ctx, space, "Pset_SpaceCommon", {"IsExternal": False})


def _box(  # noqa: PLR0913, PLR0917
    ctx: _Ctx,
    storey: Any,  # noqa: ANN401
    ifc_class: str,
    footprint: tuple[float, float, float, float],
    z: tuple[float, float],
    name: str,
) -> None:  # noqa: ANN401, PLR0913, PLR0917
    x, y, width, depth = footprint
    polyline = [(0.0, 0.0), (width, 0.0), (width, depth), (0.0, depth)]
    representation = _run(
        "geometry.add_slab_representation", file=ctx.model, context=ctx.body, depth=z[1] - z[0], polyline=polyline
    )
    _element(ctx, ifc_class, name, storey, _placement(ctx.origin[0] + x, ctx.origin[1] + y, z[0]), representation)


def _storey_content(ctx: _Ctx, storey: Any, elevation: float, label: str) -> None:  # noqa: ANN401
    w, d, h = WIDTH_M, DEPTH_M, WALL_THICKNESS_M / 2
    south = _wall(ctx, storey, elevation, (0.0, 0.0), (w, 0.0), f"Exterior south {label}")
    _wall(ctx, storey, elevation, (w, 0.0), (w, d), f"Exterior east {label}")
    _wall(ctx, storey, elevation, (w, d), (0.0, d), f"Exterior north {label}")
    _wall(ctx, storey, elevation, (0.0, d), (0.0, 0.0), f"Exterior west {label}")
    partition = _wall(ctx, storey, elevation, (PARTITION_X_M, 0.0), (PARTITION_X_M, d), f"Partition {label}")
    _fill(ctx, storey, elevation, south, ((0.0, 0.0), (w, 0.0), 3.0), "IfcDoor", f"Entrance {label}")
    _fill(ctx, storey, elevation, south, ((0.0, 0.0), (w, 0.0), 8.0), "IfcWindow", f"Window {label}")
    _fill(
        ctx, storey, elevation, partition, ((PARTITION_X_M, 0.0), (PARTITION_X_M, d), 4.0), "IfcDoor", f"Door {label}"
    )
    _slab(ctx, storey, elevation, [(0.0, 0.0), (w, 0.0), (w, d), (0.0, d)], f"Floor slab {label}", "FLOOR")
    _space(
        ctx,
        storey,
        elevation,
        [(h, h), (PARTITION_X_M - h, h), (PARTITION_X_M - h, d - h), (h, d - h)],
        ("01", "Living Room"),
    )
    _space(
        ctx,
        storey,
        elevation,
        [(PARTITION_X_M + h, h), (w - h, h), (w - h, d - h), (PARTITION_X_M + h, d - h)],
        ("02", "Bedroom"),
    )
    _box(ctx, storey, "IfcColumn", (2.85, 5.85, 0.3, 0.3), (elevation, elevation + WALL_HEIGHT_M), f"Column {label}")


def _owner_history(model: Any) -> None:  # noqa: ANN401
    """IFC2X3 makes IfcOwnerHistory mandatory on every rooted entity, so the sample needs a user and an application."""
    import ifcopenshell.api.owner.settings as owner  # noqa: PLC0415

    person = _run("owner.add_person", file=model, identification="sample", family_name="Sample")
    organisation = _run("owner.add_organisation", file=model, identification="SIQ", name="StrataIQ")
    user = _run("owner.add_person_and_organisation", file=model, person=person, organisation=organisation)
    application = _run("owner.add_application", file=model)
    owner.get_user = lambda _file: user  # type: ignore[assignment]
    owner.get_application = lambda _file: application  # type: ignore[assignment]


def build_sample_building_ifc(  # noqa: PLR0913
    path: Path,
    *,
    schema: str = "IFC4",
    storeys: int = 2,
    origin: Point2 = (0.0, 0.0),
    base_elevation_m: float = 0.0,
    millimetres: bool = True,
) -> Path:
    """A small multi-storey residence: walls with door and window openings, spaces, slabs, a stair and a column."""
    model = ifcopenshell.api.run("project.create_file", version=schema)
    if schema == "IFC2X3":
        _owner_history(model)
    project = _run("root.create_entity", file=model, ifc_class="IfcProject", name="StrataIQ Sample Project")
    length = _run("unit.add_si_unit", file=model, unit_type="LENGTHUNIT", prefix="MILLI" if millimetres else None)
    area = _run("unit.add_si_unit", file=model, unit_type="AREAUNIT")
    volume = _run("unit.add_si_unit", file=model, unit_type="VOLUMEUNIT")
    _run("unit.assign_unit", file=model, units=[length, area, volume])
    model3d = _run("context.add_context", file=model, context_type="Model")
    body = _run(
        "context.add_context",
        file=model,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=model3d,
    )
    site = _run("root.create_entity", file=model, ifc_class="IfcSite", name="Sample Site")
    building = _run("root.create_entity", file=model, ifc_class="IfcBuilding", name="Aurelia Residences")
    _run("aggregate.assign_object", file=model, products=[site], relating_object=project)
    _run("aggregate.assign_object", file=model, products=[building], relating_object=site)
    ctx = _Ctx(model, body, origin, 0.001 if millimetres else 1.0)
    levels: list[Any] = []
    for index in range(storeys + 1):
        elevation = base_elevation_m + index * STOREY_HEIGHT_M
        name = "Roof" if index == storeys else ("Ground Floor" if index == 0 else f"Floor {index}")
        storey = _run("root.create_entity", file=model, ifc_class="IfcBuildingStorey", name=name)
        _run("geometry.edit_object_placement", file=model, product=storey, matrix=_placement(*origin, elevation))
        storey.Elevation = ctx.project_length(elevation)
        _run("aggregate.assign_object", file=model, products=[storey], relating_object=building)
        levels.append((storey, elevation, name))
    for storey, elevation, name in levels[:-1]:
        _storey_content(ctx, storey, elevation, name)
    for (storey, elevation, name), _above in zip(levels[:-2], levels[1:-1], strict=True):
        _box(ctx, storey, "IfcStair", (8.3, 5.0, 1.0, 2.6), (elevation, elevation + STOREY_HEIGHT_M), f"Stair {name}")
    roof, roof_elevation, _ = levels[-1]
    _slab(
        ctx, roof, roof_elevation, [(0.0, 0.0), (WIDTH_M, 0.0), (WIDTH_M, DEPTH_M), (0.0, DEPTH_M)], "Roof slab", "ROOF"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    model.write(str(path))
    return path
