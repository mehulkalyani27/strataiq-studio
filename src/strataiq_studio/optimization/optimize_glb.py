from dataclasses import dataclass
from pathlib import Path

from strataiq_studio.constants import MAX_DRAW_CALLS, MAX_KTX2_VRAM_BYTES, MAX_LOD0_BYTES
from strataiq_studio.errors import BudgetExceededError


@dataclass(frozen=True)
class BundleBudget:
    lod0_bytes: int
    draw_calls: int
    ktx2_vram_bytes: int

    def violations(self) -> list[str]:
        checks = {
            "lod0_bytes": self.lod0_bytes > MAX_LOD0_BYTES,
            "draw_calls": self.draw_calls > MAX_DRAW_CALLS,
            "ktx2_vram_bytes": self.ktx2_vram_bytes > MAX_KTX2_VRAM_BYTES,
        }
        return [name for name, exceeded in checks.items() if exceeded]

    def enforce(self) -> None:
        exceeded = self.violations()
        if exceeded:
            raise BudgetExceededError(", ".join(exceeded))


def optimize_glb(source_path: Path, output_dir: Path) -> Path:
    raise NotImplementedError(f"{source_path} -> {output_dir}")
