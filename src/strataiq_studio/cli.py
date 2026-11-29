import argparse
import asyncio
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from strataiq_studio.agents.models import DesignJobContext
from strataiq_studio.config import Settings
from strataiq_studio.errors import PipelineError
from strataiq_studio.ingestion.dwg_dxf_to_markdown import convert_drawing_to_spec
from strataiq_studio.lineage.tracker import sha256_file
from strataiq_studio.logging_setup import configure_logging
from strataiq_studio.memory.feedback import HitlFeedbackMessage, process_feedback
from strataiq_studio.storage.local_store import LocalArtifactStore
from strataiq_studio.tower.ingest import run_floor_ingest
from strataiq_studio.tower.models import FloorIngestJob, FloorScope
from strataiq_studio.worker import consume_jobs, run_design_step

DEFAULT_TENANT_ID = "00000000-0000-0000-0000-000000000001"


def _floor_range(value: str) -> tuple[int, int]:
    first, _, last = value.partition("-")
    try:
        start, end = int(first), int(last or first)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"'{value}' is not a floor number or a range like 2-8") from error
    if start < 1 or end < start:
        raise argparse.ArgumentTypeError("floors start at 1 and a range must not run backwards")
    return start, end


def _build_showcase(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.local_tracking:
        tracking = settings.local_storage_root / "mlflow"
        tracking.mkdir(parents=True, exist_ok=True)
        settings = settings.model_copy(
            update={
                "mlflow_tracking_uri": f"sqlite:///{tracking / 'mlflow.db'}",
                "mlflow_artifact_root": str(tracking / "artifacts"),
            }
        )
    drawing: Path = args.drawing_path
    if not drawing.is_file():
        sys.stderr.write(f"Drawing not found: {drawing}\n")
        return 1
    store = LocalArtifactStore(settings.local_storage_root)
    tower_id = args.tower_id or str(uuid4())
    template_id = str(uuid4())
    uploads = store.upload_dir(args.tenant_id, tower_id)
    uploads.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(drawing, uploads / drawing.name)
    first, last = args.floors
    try:
        scope = FloorScope.SINGLE_FLOOR if first == last else FloorScope.TYPICAL_FLOOR_RANGE
        job = FloorIngestJob(
            job_id=f"local-{template_id[:8]}", tenant_id=args.tenant_id, tower_id=tower_id, template_id=template_id,
            upload_filename=drawing.name, scope=scope, floor_start=first, floor_end=last, label=args.label,
            design_vibe=args.vibe, default_floor_height_m=args.floor_height, unit_prefix=args.unit_prefix,
        )  # fmt: skip
        asyncio.run(run_floor_ingest(job, settings))
    except (PipelineError, ValueError) as error:
        sys.stderr.write(f"Pipeline failed: {error}\n")
        return 1
    bundle = store.bundle_dir(args.tenant_id, tower_id, f"tpl_{template_id}")
    page = bundle / "walkable_showcase.html"
    sys.stdout.write(f"READY\n  walkable page: {page}\n  open it:       open {page}\n  bundle:        {bundle}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strataiq-studio")
    subcommands = parser.add_subparsers(dest="command")
    subcommands.add_parser("worker", help="Run the Redis queue worker")
    to_spec = subcommands.add_parser("drawing-to-spec", help="Stage 1: .dwg/.dxf -> drawing_spec.md + floorplan.json")
    to_spec.add_argument("drawing_path", type=Path)
    to_spec.add_argument("--workspace", type=Path, default=None, help="Defaults to a folder under LOCAL_STORAGE_ROOT")
    build = subcommands.add_parser(
        "build-showcase", help="Run the whole pipeline on one drawing; needs no database, Redis or containers"
    )
    build.add_argument("drawing_path", type=Path)
    build.add_argument("--floors", type=_floor_range, default=(1, 1), help="A floor (3) or a typical range (2-8)")
    build.add_argument("--label", default=None)
    build.add_argument("--vibe", default=None, help="Design vibe passed to the AI personas")
    build.add_argument("--tenant-id", default=DEFAULT_TENANT_ID)
    build.add_argument("--tower-id", default=None, help="Defaults to a new id")
    build.add_argument("--unit-prefix", default="A")
    build.add_argument("--floor-height", type=float, default=3.0)
    build.add_argument(
        "--local-tracking",
        action="store_true",
        help="Track runs in a local SQLite MLflow store under LOCAL_STORAGE_ROOT instead of MLFLOW_TRACKING_URI",
    )
    ai_design = subcommands.add_parser("ai-design", help="Run only the AI Art Director step on a job dir")
    ai_design.add_argument("--job-dir", type=Path, required=True)
    ai_design.add_argument("--brief", default="Modern, warm, family-friendly apartment.")
    ai_design.add_argument("--tenant-id", default="local-dev")
    ai_design.add_argument("--project-id", default="local-project")
    ai_design.add_argument("--job-id", default=None)
    ai_design.add_argument("--source-file", type=Path, default=None)
    ai_design.add_argument("--bundle-version", default=None, help="Publish outputs to the project bundle dir")
    feedback = subcommands.add_parser("record-feedback", help="Record a human edit of an AI-generated patch")
    feedback.add_argument("--tenant-id", required=True)
    feedback.add_argument("--ai-patch", type=Path, required=True)
    feedback.add_argument("--human-patch", type=Path, required=True)
    feedback.add_argument("--operator-id", default=None)
    feedback.add_argument("--job-dir", type=Path, default=None)
    feedback.add_argument("--project-id", default=None)
    feedback.add_argument("--bundle-version", default=None)
    feedback.add_argument("--rejected", action="store_true", help="Operator did not approve the design")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "drawing-to-spec":
        settings = Settings()
        workspace = args.workspace or settings.local_storage_root / "workspaces" / "local" / args.drawing_path.stem
        artifacts = convert_drawing_to_spec(args.drawing_path, workspace)
        sys.stdout.write(f"{artifacts.markdown_path}\n{artifacts.floorplan_path}\n")
        return 0
    if args.command == "build-showcase":
        return _build_showcase(args)
    if args.command == "worker":
        asyncio.run(consume_jobs(Settings()))
        return 0
    if args.command == "ai-design":
        settings = Settings()
        ctx = DesignJobContext(
            job_id=args.job_id or args.job_dir.name,
            tenant_id=args.tenant_id,
            project_id=args.project_id,
            job_dir=args.job_dir,
            brief=args.brief,
            source_drawing_sha256=sha256_file(args.source_file) if args.source_file else "",
            policy_snapshot={
                "agent_provider": settings.agent_provider.value,
                "self_learning_enabled": settings.self_learning_enabled,
                "ai_design_max_turns": settings.ai_design_max_turns,
            },
        )
        result = asyncio.run(run_design_step(ctx, settings))
        if result and args.bundle_version:
            LocalArtifactStore(settings.local_storage_root).publish_design_outputs(
                args.tenant_id, args.project_id, args.bundle_version, args.job_dir
            )
        sys.stdout.write(f"{result.model_dump_json(exclude={'steps', 'patch'}) if result else 'AI design disabled'}\n")
        return 0
    if args.command == "record-feedback":
        message = HitlFeedbackMessage(
            tenant_id=args.tenant_id,
            ai_generated_patch=json.loads(args.ai_patch.read_text(encoding="utf-8")),
            human_approved_patch=json.loads(args.human_patch.read_text(encoding="utf-8")),
            operator_id=args.operator_id,
            job_dir=args.job_dir,
            project_id=args.project_id,
            bundle_version=args.bundle_version,
            approved=not args.rejected,
        )
        outcome = process_feedback(message, Settings())
        sys.stdout.write(f"{outcome.feedback.model_dump_json() if outcome else 'self-learning disabled'}\n")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
