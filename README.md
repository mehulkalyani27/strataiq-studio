# strataiq-studio

Python 3.12 worker: CAD/BIM ingestion, Blender Cycles lightmap baking, non-destructive revision diffing, glTF optimization (Meshopt + KTX2).

## Run

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
strataiq-studio --help
pytest
ruff check . && mypy
```

The Dockerfile bundles Blender 4.2 (headless), Node 22 with `@gltf-transform/cli`, and KTX-Software.

`contracts/` holds the JSON schemas shared with the backend and frontend. All pipeline stages are stubs that raise `NotImplementedError`.

## Structure

- `constants.py`, `errors.py` (`PipelineError` hierarchy), `contracts.py` (schema-validated loading), `config.py` (validated settings)
- `ingestion/`, `baking/`, `optimization/`, `versioning/`, `ai_tagging/` single-purpose stages; each boundary validates input before work starts

## AI Art Director (MCP)

The Art Director never generates meshes or Blender scripts. It only calls 7 schema-validated MCP tools that edit `<job_dir>/hitl_override_patch.json` (validated against `contracts/hitl_override_patch.schema.json`) after deterministic guardrails (IFC material ontology, 2D wall/door/furniture collision, safe lighting ranges, camera inside floor bounds). Rejections return `GUARDRAIL_REJECTED: ...` so the agent can self-correct. A human must still approve the draft in the frontend.

The step runs as a sub-step of `RECONSTRUCTING` (the 7-stage enum is unchanged) and is fail-safe: any adapter error falls back to a default patch.

Run the MCP server (stdio, or `--transport streamable-http --port 8765`) on a job dir containing `floorplan.json`:

```sh
python -m strataiq_studio.mcp_server.server --workspace /path/to/job_dir
```

Try it interactively with Gemini CLI (`.gemini/settings.json` registers `strataiq_art_director`):

```sh
export STRATAIQ_JOB_DIR=/path/to/job_dir   # contains floorplan.json
cd strataiq-studio && gemini             # then run /mcp to list the 7 tools
strataiq-studio ai-design --job-dir "$STRATAIQ_JOB_DIR" --brief "Warm modern 2BHK"   # headless
```

Switch provider with `AGENT_PROVIDER` in `.env`: `GEMINI_CLI` (local, default in `.env.example`), `API_GEMINI` / `API_LITELLM` (cloud, 10s per-inference cap, stub), `LOCAL_VLLM` (needs `LOCAL_VLLM_BASE_URL`, 600s cold-start TTL, stub), or `DISABLED`. `mcp` is pinned `<2` because 2.x renamed `FastMCP`.

## Worker

`strataiq-studio worker` blocks on the Redis queue (`STRATAIQ_STUDIO_QUEUE`, default `strataiq:studio:jobs`; work files under `STRATAIQ_STUDIO_WORK_DIR`, default `.work`) and logs each job id it receives. Pipeline stages are still stubs, so jobs are skipped with a warning.
