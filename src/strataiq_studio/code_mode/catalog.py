from dataclasses import dataclass
from typing import Final

STRUCTURAL_SURFACE_CLASSES: Final[frozenset[str]] = frozenset(
    {"IfcSlab", "IfcColumn", "IfcBeam", "IfcWall", "IfcWallStandardCase"}
)
OPAQUE_SURFACE_CLASSES: Final[frozenset[str]] = STRUCTURAL_SURFACE_CLASSES | {"IfcCovering"}
TRANSPARENT_SURFACE_CLASSES: Final[frozenset[str]] = frozenset({"IfcWindow", "IfcDoor"})
RESTRICTED_FOR_STRUCTURAL_CATEGORIES: Final[frozenset[str]] = frozenset({"glass", "water"})
FURNISHABLE_ROOM_TYPES: Final[frozenset[str]] = frozenset({"living", "bedroom", "dining"})

_ROOM_TYPE_KEYWORDS: Final[tuple[tuple[str, str], ...]] = (
    ("living", "living"),
    ("lounge", "living"),
    ("bed", "bedroom"),
    ("master", "bedroom"),
    ("dining", "dining"),
    ("kitchen", "kitchen"),
    ("bath", "bathroom"),
    ("toilet", "bathroom"),
    ("wc", "bathroom"),
)


@dataclass(frozen=True)
class MaterialPreset:
    preset_id: str
    label: str
    category: str
    allowed_surface_classes: frozenset[str]


@dataclass(frozen=True)
class StagingAssetSpec:
    asset_id: str
    label: str
    width_m: float
    depth_m: float
    room_types: frozenset[str]


MATERIAL_PRESETS: Final[tuple[MaterialPreset, ...]] = (
    MaterialPreset("matte_white_paint", "Matte white paint", "paint", OPAQUE_SURFACE_CLASSES),
    MaterialPreset("warm_grey_plaster", "Warm grey plaster", "plaster", OPAQUE_SURFACE_CLASSES),
    MaterialPreset("oak_engineered", "Engineered oak", "wood", frozenset({"IfcSlab", "IfcCovering", "IfcDoor"})),
    MaterialPreset(
        "polished_concrete",
        "Polished concrete",
        "concrete",
        frozenset({"IfcSlab", "IfcWall", "IfcWallStandardCase", "IfcCovering"}),
    ),
    MaterialPreset("vitrified_tile_beige", "Vitrified tile (beige)", "tile", frozenset({"IfcSlab", "IfcCovering"})),
    MaterialPreset("clear_glass", "Clear glass", "glass", TRANSPARENT_SURFACE_CLASSES),
    MaterialPreset("frosted_glass", "Frosted glass", "glass", TRANSPARENT_SURFACE_CLASSES),
    MaterialPreset("reflecting_water", "Reflecting water", "water", frozenset({"IfcCovering"})),
)

STAGING_ASSETS: Final[tuple[StagingAssetSpec, ...]] = (
    StagingAssetSpec("sofa_3_seater", "3-seater sofa", 2.1, 0.95, frozenset({"living"})),
    StagingAssetSpec("coffee_table", "Coffee table", 1.1, 0.6, frozenset({"living"})),
    StagingAssetSpec("bed_queen", "Queen bed", 1.6, 2.1, frozenset({"bedroom"})),
    StagingAssetSpec("wardrobe_2_door", "2-door wardrobe", 1.2, 0.6, frozenset({"bedroom"})),
    StagingAssetSpec("dining_table_4", "4-seat dining table", 1.4, 0.9, frozenset({"dining", "living"})),
    StagingAssetSpec("tv_unit", "TV unit", 1.6, 0.4, frozenset({"living", "bedroom"})),
)

HDRI_PRESETS: Final[tuple[str, ...]] = ("studio_soft", "overcast_day", "golden_hour", "clear_noon")

_PRESETS_BY_ID: Final[dict[str, MaterialPreset]] = {p.preset_id: p for p in MATERIAL_PRESETS}
_ASSETS_BY_ID: Final[dict[str, StagingAssetSpec]] = {a.asset_id: a for a in STAGING_ASSETS}


def get_material_preset(preset_id: str) -> MaterialPreset | None:
    return _PRESETS_BY_ID.get(preset_id)


def get_staging_asset(asset_id: str) -> StagingAssetSpec | None:
    return _ASSETS_BY_ID.get(asset_id)


def list_presets(category: str | None = None) -> list[MaterialPreset]:
    return [p for p in MATERIAL_PRESETS if category is None or p.category == category]


def list_assets(room_type: str | None = None) -> list[StagingAssetSpec]:
    return [a for a in STAGING_ASSETS if room_type is None or room_type in a.room_types]


def room_type_of(room_name: str) -> str:
    lowered = room_name.lower()
    return next((room_type for keyword, room_type in _ROOM_TYPE_KEYWORDS if keyword in lowered), "other")
