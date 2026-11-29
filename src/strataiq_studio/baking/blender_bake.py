from pathlib import Path

from strataiq_studio.constants import BLENDER_HEADLESS_ARGS


def build_blender_command(script_path: Path, scene_path: Path) -> list[str]:
    return ["blender", *BLENDER_HEADLESS_ARGS, str(scene_path), "--python", str(script_path)]


def bake_lightmap(scene_path: Path, output_dir: Path) -> Path:
    raise NotImplementedError(f"{scene_path} -> {output_dir}")
