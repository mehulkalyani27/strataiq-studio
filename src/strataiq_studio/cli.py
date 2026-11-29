import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from strataiq_studio.config import Settings
from strataiq_studio.logging_setup import configure_logging
from strataiq_studio.worker import consume_jobs, run_ai_design_substep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="strataiq-studio")
    subcommands = parser.add_subparsers(dest="command")
    run_local = subcommands.add_parser("run-local", help="Run the pipeline on a local drawing")
    run_local.add_argument("input_path")
    subcommands.add_parser("worker", help="Run the Redis queue worker")
    ai_design = subcommands.add_parser("ai-design", help="Run only the AI Art Director step on a job dir")
    ai_design.add_argument("--job-dir", type=Path, required=True)
    ai_design.add_argument("--brief", default="Modern, warm, family-friendly apartment.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run-local":
        sys.stdout.write(f"run-local not implemented yet: {args.input_path}\n")
        return 0
    if args.command == "worker":
        asyncio.run(consume_jobs(Settings()))
        return 0
    if args.command == "ai-design":
        result = asyncio.run(run_ai_design_substep(args.job_dir, args.brief, Settings()))
        sys.stdout.write(f"{result.model_dump_json() if result else 'AI design disabled'}\n")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
