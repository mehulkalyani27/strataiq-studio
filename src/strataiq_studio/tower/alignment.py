import numpy as np

from strataiq_studio.tower.models import AlignmentMethod, AlignmentResult, TemplateManifest

Point2 = tuple[float, float]
VOTE_BIN_M = 0.05
MIN_VOTES = 4
MIN_VOTE_CONFIDENCE = 0.25
MAX_POINTS = 1500
OVERLAP_TOLERANCE_M = 0.15
MIN_CORE_OVERLAP = 0.1


def wall_points(walls: list[tuple[Point2, Point2]]) -> np.ndarray:
    points = np.array([p for wall in walls for p in wall], dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return points
    points = np.unique(np.round(points, 3), axis=0)
    if len(points) > MAX_POINTS:
        points = points[np.linspace(0, len(points) - 1, MAX_POINTS).astype(int)]
    return points


def vote_translation(new_pts: np.ndarray, ref_pts: np.ndarray) -> tuple[Point2, float, int] | None:
    """Hough-style vote: every (reference, new) endpoint pair proposes a translation; the densest bin wins."""
    if len(new_pts) == 0 or len(ref_pts) == 0:
        return None
    diffs = (ref_pts[None, :, :] - new_pts[:, None, :]).reshape(-1, 2)
    bins = np.round(diffs / VOTE_BIN_M).astype(int)
    unique, counts = np.unique(bins, axis=0, return_counts=True)
    best = int(np.argmax(counts))
    members = diffs[(bins == unique[best]).all(axis=1)]
    translation = (float(members[:, 0].mean()), float(members[:, 1].mean()))
    return translation, float(counts[best]) / min(len(new_pts), len(ref_pts)), int(counts[best])


def overlap_score(new_pts: np.ndarray, ref_pts: np.ndarray, translation: Point2) -> float:
    if len(new_pts) == 0 or len(ref_pts) == 0:
        return 0.0
    moved = new_pts + np.array(translation)
    distances = np.linalg.norm(moved[:, None, :] - ref_pts[None, :, :], axis=2).min(axis=1)
    return float((distances <= OVERLAP_TOLERANCE_M).mean())


def _manifest_points(manifest: TemplateManifest) -> np.ndarray:
    return wall_points([(w.start, w.end) for w in manifest.walls])


def compute_alignment(
    walls: list[tuple[Point2, Point2]],
    core_local: Point2 | None,
    bbox_center_xy: Point2,
    reference: TemplateManifest | None,
) -> AlignmentResult:
    """Offset (x, z) that places this template's local frame into the tower frame; translation only."""
    if reference is None:
        return AlignmentResult(offset_xy=(0.0, 0.0), method=AlignmentMethod.REFERENCE, confidence=1.0)
    ref_offset = reference.alignment.offset_xy
    new_pts, ref_pts = wall_points(walls), _manifest_points(reference)
    ref_world_pts = ref_pts + np.array(ref_offset) if len(ref_pts) else ref_pts

    if core_local is not None and reference.core_centroid_xy is not None:
        core_offset = (
            reference.core_centroid_xy[0] + ref_offset[0] - core_local[0],
            reference.core_centroid_xy[1] + ref_offset[1] - core_local[1],
        )
        overlap = overlap_score(new_pts, ref_world_pts, core_offset)
        if overlap >= MIN_CORE_OVERLAP:
            return AlignmentResult(
                offset_xy=core_offset, method=AlignmentMethod.CORE_CENTROID, confidence=round(max(overlap, 0.5), 3)
            )

    voted = vote_translation(new_pts, ref_world_pts)
    if voted and voted[1] >= MIN_VOTE_CONFIDENCE and voted[2] >= MIN_VOTES:
        return AlignmentResult(
            offset_xy=voted[0], method=AlignmentMethod.WALL_GRID_VOTE, confidence=round(min(1.0, voted[1]), 3)
        )

    if core_local is not None and reference.core_centroid_xy is not None:
        fallback = (
            reference.core_centroid_xy[0] + ref_offset[0] - core_local[0],
            reference.core_centroid_xy[1] + ref_offset[1] - core_local[1],
        )
        return AlignmentResult(offset_xy=fallback, method=AlignmentMethod.CORE_CENTROID, confidence=0.3)
    center_offset = (
        reference.bbox_center_xy[0] + ref_offset[0] - bbox_center_xy[0],
        reference.bbox_center_xy[1] + ref_offset[1] - bbox_center_xy[1],
    )
    return AlignmentResult(offset_xy=center_offset, method=AlignmentMethod.BBOX_CENTER, confidence=0.2)
