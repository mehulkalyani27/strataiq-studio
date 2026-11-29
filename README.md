# strataiq-studio

Python 3.12 worker: DXF/DWG ingestion, Code Mode multi-persona design, real-time-lit walkable WebView export.

## Run

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
strataiq-studio --help
pytest
ruff check . && mypy
```

The Dockerfile is a plain Python image: lighting is real-time, so there is no Blender, Node or texture tooling to install.

`contracts/` holds the JSON schemas shared with the backend and frontend. All pipeline stages are stubs that raise `NotImplementedError`.

## Structure

- `constants.py`, `errors.py` (`PipelineError` hierarchy), `contracts.py` (schema-validated loading), `config.py` (validated settings)
- `ingestion/`, `geometry/`, `webview/`, `tower/` single-purpose stages; each boundary validates input before work starts

## AI Art Director (Code Mode)

Five personas design the scene by writing short Python scripts against one typed SDK (`sdk: StrataSceneSDK`, `src/strataiq_studio/code_mode/`). The LLM never produces geometry and never runs arbitrary code: every script is parsed with `ast`, checked against a whitelist, and executed in a locked namespace (only `sdk`, `math` and a handful of pure builtins; no imports, files, network, `with`/`try`, function definitions or underscore attributes) with a 5s timeout and an instruction cap. A persona can only call the SDK methods it is entitled to. The SDK mutates a declarative `HitlOverridePatch` (`contracts/hitl_override_patch.schema.json`) after deterministic guardrails (IFC material ontology, wall/door/furniture clearance with a 0.9m door path, safe lighting ranges, camera inside floor bounds). Every patch entry is tagged with `persona_id` and `lineage_step_id`.

| Persona | SDK calls | Output |
|---|---|---|
| `spatial_architect` | `set_camera_tour` | spawn + tour waypoints |
| `material_specifier` | `list_materials`, `assign_material` | floors, facade, ceilings (uses tenant priors) |
| `lighting_director` | `set_lighting` | real-time lighting rig: sun, shadows, room lights, sky (uses tenant priors) |
| `staging_specialist` | `list_staging_assets`, `place_asset` | furniture; retries once after a guardrail rejection |
| `design_critic` | none (deterministic) | 0.0-1.0 score; at most 1 targeted refinement of the weakest persona |

The 7-stage `PipelineStage` enum is unchanged: the design step runs under `RECONSTRUCTING` and is fail-safe (any failure writes a default patch).

```sh
strataiq-studio ai-design --job-dir /path/to/job_dir --tenant-id acme --project-id aurelia --brief "Warm modern 2BHK"
```

`job_dir` needs a `floorplan.json`. Outputs: `hitl_override_patch.json`, `lineage.json`, `code_mode_scripts/`.

**Providers** (`AGENT_PROVIDER`): `CLAUDE_CLI` runs `claude -p` with the persona prompt as the system prompt and the design context on stdin, using your already-logged-in local CLI (`CLAUDE_CLI_BIN`, optional `CLAUDE_MODEL`). It runs from an empty scratch directory with every tool, user/project setting, slash command and MCP server disabled and nothing written to disk (`--bare` is not used because it skips the CLI's login). It is meant for development and testing on a machine where you are signed in to Claude Code; a production service should use an API-key provider, which is not implemented yet. `LOCAL_VLLM` is a typed stub behind the same `LlmRuntimeProvider` protocol. `DISABLED` makes design jobs fail, since there is no default design. Only the provider layer knows which model is used.

**Lineage**: `lineage.json` records input hashes (source drawing, floorplan, policy snapshot), every agent step (script text and sha256, SDK calls, guardrail rejections, duration), the patch hash and, later, the compiled GLB hash and human sign-off. `lineage_sha256` covers the design-time content only, so it stays stable when baking and sign-off are added.

**Agent memory** (`src/strataiq_studio/memory/`): two tenant-isolated stores under `<LOCAL_STORAGE_ROOT>/memory/<tenant_id>/`.
- *Episodic* (`episodic.jsonl`): one record per design run with an architectural signature (room count, area, ceiling height, room types, windows, aspect ratio), the AI patch, critic score, guardrail rejections and, after review, the human feedback (approval, material swaps, lighting adjustments, asset repositions). Appends use a file lock; recall (`retrieve_similar_episodes`) scores room count, area and room-type overlap and boosts human-approved cases.
- *Procedural* (`procedural.json`): playbook rules (`target_persona`, `condition_tags`, `directive`, validated `reference_code_snippet`, `confidence_score`, `evidence_episode_ids`, `version`, `active`). When feedback arrives, a deterministic pass promotes a repeated correction (same material swap, same exposure direction, same asset repositioned) to an active rule at 2+ episodes, and decays or deactivates a rule an operator later reverses (-0.3 confidence per reversal, +0.05 recovery per reaffirmation). `MEMORY_LLM_ENRICHMENT=true` lets the active provider polish directives; it never blocks.
- *Use*: before the personas run, similar episodes and matching rules are injected into every persona's context as `EPISODIC_CASE_PRIORS` and `PROCEDURAL_PLAYBOOK_RULES`. `lineage.json` records `recalled_episode_ids` and `applied_procedural_rule_ids`; MLflow logs `episodic_priors_count`, `procedural_rules_count` and, after review, `human_acceptance_rate` and `human_override_rate`.
- *Feedback*: `strataiq-studio record-feedback --tenant-id T --ai-patch a.json --human-patch h.json`, or a message on the `strataiq:studio:hitl-feedback` Redis list (what the backend's `POST /projects/{slug}/hitl-feedback` pushes). Disable all of it with `SELF_LEARNING_ENABLED=false`.

**Storage** (`storage/local_store.py`): `LocalArtifactStore` reads uploads from `<LOCAL_STORAGE_ROOT>/tenants/<tenant>/projects/<project>/uploads/` and writes `scene.opt.glb`, `lightmap.ktx2`, `manifest.json`, `hitl_override_patch.json` and `lineage.json` atomically into `.../bundles/<version>/` (`ai-design --bundle-version v1` publishes the design outputs there). Ids and filenames are validated and resolved paths are confined to the root, symlinks included.

**MLflow**: each run logs a parent run (tags `tenant_id`, `project_id`, `agent_provider`, `source_sha256`; metrics `total_agent_duration_ms`, `critic_final_score`, `guardrail_rejection_rate`, later `human_acceptance_rate`), one child run per step (`duration_ms`, `ast_valid`, `guardrail_rejections`, `critic_score`) and the patch, lineage and scripts as artifacts. If MLflow is unreachable it degrades to `mlflow_fallback.jsonl` in the job dir; telemetry never fails a job. Set `MLFLOW_TRACKING_URI` (a `sqlite:///...` URI also works without a server).

Limits: the sandbox is in-process (AST whitelist, trace-based timeout and instruction cap). It does not bound memory, so for untrusted multi-tenant production run it in an isolate or subprocess; the SDK signatures are kept simple for that move.

## Worker

`strataiq-studio worker` blocks on the Redis queue (`STRATAIQ_STUDIO_QUEUE`, default `strataiq:studio:jobs`; scratch files under `STRATAIQ_STUDIO_WORK_DIR`, default `.work`) and logs each job id it receives. Pipeline stages are still stubs, so jobs are skipped with a warning.

## Floor templates (tower ingest)

The worker also consumes `FLOOR_TEMPLATE_INGEST` JSON jobs from the backend: `tower/ingest.py` reads the upload from the store, parses it, places it in a datum-centred frame, aligns it to the tower's reference template, pre-flights the drawing, runs the personas (a disabled or failing provider fails the job), resolves the lighting, and writes `bundles/tpl_<id>/{template_manifest.json,floorplan.json,hitl_override_patch.json,lineage.json,scene.glb,walkable_showcase.html,...}`. It then calls the backend (`BACKEND_API_URL`, `INTERNAL_API_TOKEN`); a failure is reported as `FAILED` with the reason.

- **Geometry-first ingestion** (`ingestion/cad_primitives.py`, `scale.py`, `walls.py`, `layout.py`, `dxf_parser.py`): layer names, block names and room labels are never used to decide what something is. Nested blocks are expanded; hidden/frozen layers and dashed linetypes (beams, grid, centre lines) are ignored. Walls are pairs of parallel lines a wall-thickness apart (a centre line between them is recognised and excluded; furniture, site and dimension pairs are dropped by thickness and connectivity); door swings are ~90° arcs with a leaf line, windows are glazing strips or gaps between collinear wall ends, and wide unwalled gaps are treated as open passages. Rooms are the enclosed holes of the wall network, named by the most word-like text inside (never numbers or dimensions); dwellings are rooms joined by doors. Scale comes from `$INSUNITS`, cross-checked against building extent and door-swing radius, and the geometry wins with a note when they disagree. Core rooms (lift, stair, core, shaft) define the datum; doorways are cut into the walls so floors are walkable.
- **Scale**: `$INSUNITS`, else inferred from the drawing extents; an ambiguous result sets `needs_confirmation`, and `overall_length_m` fixes it.
- **Sample drawings**: `python scripts/generate_sample_dxf.py out.dxf --variant 2bhk|typical|penthouse --units m|mm --origin X Y` (double-line walls, door swings, glazing strips).
- **Loud failures**: there are no fallbacks. A drawing without detectable walls, enclosed rooms, a dwelling outline or a door is rejected at pre-flight, naming the missing geometry, the scale used, the counts found and entities per layer. A missing or failing `claude` CLI (exit code, reason and stderr are reported), a persona without a valid script, or an unreachable `MLFLOW_TRACKING_URI` all raise `PipelineExecutionError`, and the job is reported `FAILED` with that text (shown in the portal).
- **Limits**: IFC/FBX and `FULL_BUILDING_3D` are not implemented; only translation alignment is supported.
- **Tower style**: `tower/style.py` keeps `style_profile.json` per tower (adopted from the first template, refreshed only from a human-approved patch of that same template) and forces the sun to match it.

## Drawing to walkable showcase

- **Stage 1** `ingestion/dwg_dxf_to_markdown.py` (`strataiq-studio drawing-to-spec plan.dxf`): `drawing_spec.md` + `floorplan.json` with no AI. `.dwg` is converted locally to DXF first (the original is never modified) with the ODA File Converter (`ODA_FILE_CONVERTER`, `PATH` or the macOS app folder) or LibreDWG's `dwg2dxf` (`brew install libredwg`, `LIBREDWG_DWG2DXF`, `PATH`); with neither installed the error says how to install one, or upload a `.dxf`. The same conversion runs for uploads in the worker and in `strataiq-studio build-showcase`. The persona context drops the layer list, raw text and JSON twin first when `drawing_spec.md` is longer than the prompt budget.
- **Stage 2** `geometry/` + `code_mode/sdk.py`: the personas also get `get_drawing`, `configure_geometry`, `set_viewer_experience` (spatial architect) and `set_ambient_mood` (lighting director), all range- and reference-checked (`geometry/viewer_config.py`: plain text only, real room and unit ids). `geometry/compiler.py` extrudes walls around the measured door and window openings, floor and ceiling slabs, unit pick shells and staged furniture into an unlit PBR `scene.glb`. The GLB carries per-face normals and PBR materials and no baked lighting. `geometry/lighting.py` resolves the design rig and mood into a `LightingSpec` (sun direction, colour and intensity from elevation and azimuth; sky, hemisphere and environment per HDRI preset and mood; up to eight room lights sized by room area and coloured by `room_light_kelvin`; a shadow volume fitted to the model; AO settings). It is the single source of truth: it is written into `template_manifest.json` and the standalone HTML, and `tests/fixtures/lighting_vectors.json` is a shared contract that the frontend's `npm run check:lighting` verifies its mirrored formula against.
- **Stage 3** `webview/exporter.py` embeds `webview/runtime.bundle.js`, the model and the config into `walkable_showcase.html`. The runtime source is `webview_runtime/` (`cd webview_runtime && npm install && npm run build` regenerates the committed bundle).
- A floor ingest writes `drawing_spec.md`, `floorplan.json`, `scene_plan.json`, `scene.glb` and `walkable_showcase.html` into the template bundle; the manifest `assets` gain `scene_glb`, `walkable_html`, `drawing_spec_md` and `bake.status` is `REALTIME`. `webview_runtime/src/lighting.js` applies the spec: ACES tone mapping, a PCF soft shadow map, a `RoomEnvironment` reflection map, hemisphere fill, the sun, room lights and a GTAO ambient-occlusion pass. AO switches itself off, with a visible note, on software rendering, touch devices or a sustained low frame rate; `?ao=on` / `?ao=off` override it.
