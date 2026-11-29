import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from strataiq_studio.agents.models import DesignJobContext
from strataiq_studio.config import Settings
from strataiq_studio.ingestion.dwg_dxf_to_markdown import convert_drawing_to_spec
from strataiq_studio.lineage.tracker import sha256_file
from strataiq_studio.logging_setup import configure_logging
from strataiq_studio.memory.feedback import HitlFeedbackMessage, process_feedback
from strataiq_studio.storage.local_store import LocalArtifactStore
from strataiq_studio.worker import consume_jobs, run_design_step


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strataiq-studio")
    subcommands = parser.add_subparsers(dest="command")
    run_local = subcommands.add_parser("run-local", help="Run the pipeline on a local drawing")
    run_local.add_argument("input_path")
    subcommands.add_parser("worker", help="Run the Redis queue worker")
    to_spec = subcommands.add_parser("drawing-to-spec", help="Stage 1: .dwg/.dxf -> drawing_spec.md + floorplan.json")
    to_spec.add_argument("drawing_path", type=Path)
    to_spec.add_argument("--workspace", type=Path, default=None, help="Defaults to a folder under LOCAL_STORAGE_ROOT")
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
    if args.command == "run-local":
        sys.stdout.write(f"run-local not implemented yet: {args.input_path}\n")
        return 0
    if args.command == "drawing-to-spec":
        settings = Settings()
        workspace = args.workspace or settings.local_storage_root / "workspaces" / "local" / args.drawing_path.stem
        artifacts = convert_drawing_to_spec(args.drawing_path, workspace)
        sys.stdout.write(f"{artifacts.markdown_path}\n{artifacts.floorplan_path}\n")
        return 0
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
