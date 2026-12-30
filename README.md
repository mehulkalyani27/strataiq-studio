# strataiq-studio

Python 3.12 worker: one ISO 16739-1 IFC model or DWG/DXF drawing in, one walkable 3D building out. Validation, ISO-structured `drawing_spec.md`, Code Mode multi-persona design, real-time-lit `scene.glb` and a self-contained `walkable_showcase.html`.

## Run

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
strataiq-studio --help
pytest
ruff check . && mypy        # mypy runs with strict = true
```

The Dockerfile is a plain Python image: lighting is real-time, so there is no Blender, Node or texture tooling to install.

`contracts/` holds the JSON schemas shared with the backend and frontend (`floorplan`, `template_manifest`, `building_manifest`, `hitl_override_patch`); `template_manifest` and `building_manifest` are generated from the Pydantic models and a test keeps them in sync.

## Structure

- `constants.py`, `errors.py` (`PipelineError` hierarchy), `contracts.py` (schema-validated loading), `config.py` (validated settings)
- `ingestion/`: `source_format.py` (the upload gate), `extract.py` (Stage 1 entry point used by the worker and the CLI), `ifc_parser.py` and `dxf_parser.py` (both produce `parsed.ParsedDrawing`), `dwg_converter.py`, `datum.py` (local datum, doorway cuts), `drawing_spec.py` and `spec_models.py` (the canonical spec), `preflight.py`
- `geometry/` (GLB compiler, lighting), `webview/` (exporter and runtime bundle), `code_mode/`, `agents/`, `memory/`, `lineage/`
- `tower/`: `ingest.py` (one building job end to end), `showcase.py`, `playable.py` (spawn, tour, unit shells per storey), `models.py` (job, completion and template manifest contracts), `callback.py`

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

**Storage** (`storage/local_store.py`): `LocalArtifactStore` reads uploads from `<LOCAL_STORAGE_ROOT>/tenants/<tenant>/projects/<project>/uploads/` and writes bundle files atomically into `.../bundles/<version>/` (`ai-design --bundle-version v1` publishes the design outputs there). Ids and filenames are validated and resolved paths are confined to the root, symlinks included.

**MLflow**: each run logs a parent run (tags `tenant_id`, `project_id`, `agent_provider`, `source_sha256`; metrics `total_agent_duration_ms`, `critic_final_score`, `guardrail_rejection_rate`, later `human_acceptance_rate`), one child run per step (`duration_ms`, `ast_valid`, `guardrail_rejections`, `critic_score`) and the patch, lineage and scripts as artifacts. If MLflow is unreachable the job fails with a `PipelineExecutionError` naming the tracking URI (no silent fallback). Set `MLFLOW_TRACKING_URI` (a `sqlite:///...` URI also works without a server).

Limits: the sandbox is in-process (AST whitelist, trace-based timeout and instruction cap). It does not bound memory, so for untrusted multi-tenant production run it in an isolate or subprocess; the SDK signatures are kept simple for that move.

## Worker

`strataiq-studio worker` blocks on the Redis queue (`STRATAIQ_STUDIO_QUEUE`, default `strataiq:studio:jobs`) and the HITL feedback list. A job is a `BuildingIngestJob` (`job_type: BUILDING_INGEST`, ids and the stored upload name, nothing else); anything else is logged and discarded. Every job ends in a callback to the backend (`BACKEND_API_URL`, `INTERNAL_API_TOKEN`): READY with the derived building, or FAILED with the exact reason (`ExceptionType: message`), which the portal shows.

## One file to a walkable building

`tower/ingest.py` runs the whole pipeline once per upload; `strataiq-studio build-showcase model.ifc` runs the same thing with no database, Redis or containers (`--local-tracking` keeps MLflow in SQLite under `LOCAL_STORAGE_ROOT`). There are no configuration inputs: building name, storeys, heights and units come from the file.

1. **Source gate** (`ingestion/source_format.py`, mirrored by the backend and the portal): magic bytes and structure, never just the extension. `.ifc` needs `ISO-10303-21;`, a complete header with `FILE_DESCRIPTION`/`FILE_NAME`/`FILE_SCHEMA` (`IFC2X3`, `IFC4`, `IFC4X3`, `IFC4X3_ADD1`, `IFC4X3_ADD2`), `DATA;` and `END-ISO-10303-21;`; `.dwg` needs `AC1015`-`AC1032`; `.dxf` needs `0/SECTION`, an `ENTITIES` section and `0/EOF` (or the binary sentinel). Everything else, including `.obj`, `.fbx`, `.stl`, `.blend` and extensions that contradict the content, raises `SourceValidationError` (`SOURCE_VALIDATION_FAILED`, a `PipelineExecutionError`).
2. **Conformance gate** (`conformance/`): a well-formed file must also meet the StrataIQ profile for its format, or the job fails with a `ConformanceError` (`CONFORMANCE_FAILED`) that lists every violation (`[RULE] message (layer or element)`). Rules live in `conformance/profiles/`, not in code.
   - **IFC** (`ifc-strataiq-v1.ids`, run with `ifctester`, plus code checks for what IDS cannot express). IFC4 only. The header must declare an IFC4 Reference View or Design Transfer View (`IFC-VIEW-DEFINITION`). A building, storeys, spaces and walls must exist, and spaces, walls, doors and windows must belong to a storey (`IFC-IDS`). The length unit is metres or millimetres, and walls and spaces have a representation. The model must pass IfcOpenShell's schema validation (`IFC-SCHEMA-VALIDITY`, errors only; EXPRESS WHERE rules are not run), and every wall and space representation must produce 3D geometry (`IFC-GEOMETRY`).
   - **DXF/DWG** (a DWG is checked after conversion): the drawing must follow one of the accepted layer standards, and passes if it fully conforms to either. The closest one is named in the error when it fits neither, and mixing the two in one drawing fails. Every layer holding entities needs a name from that standard, a wall layer needs geometry, wall/door/window layers hold only drawing geometry (no text or dimensions), and `$INSUNITS` is set to mm, cm, m, inches or feet.
     - `ncs-v1.yaml`, US National CAD Standard: `A-WALL`, `A-DOOR`, `A-GLAZ`, `A-ANNO-TEXT` style names. The pattern is not yet verified against the paid NCS text.
     - `iso13567-v1.yaml` and `iso13567-sfb-v1.yaml`, ISO 13567-2 fixed-width fields: Agent (2), Element (6), Presentation (2), then the optional Status, Sector, Phase, Projection, Scale, Work package and user fields, for example `A-251025E-`. The widths and reserved codes come from the 1998 edition. The element field takes codes from a classification table, one profile per table: `iso13567-v1` uses Uniclass 2015 (`EF_25_10` walls, `EF_25_30_25` doors, `EF_25_30_97` windows, so `2510`, `253025`, `253097`), and `iso13567-sfb-v1` uses CI/SfB Table 1 (`21`/`22` walls, `31`/`32` secondary elements to external/internal walls). CI/SfB does not separate windows from doors, so those layers are an `opening` role and the geometry tells them apart. The CI/SfB code assignments come from secondary sources, not the manual. The Presentation field's `A`/`T` mark annotation. The tables are editable in the YAML.
   - `strataiq-studio check-conformance file` prints the JSON report as its last stdout line (exit 0 conforms, 3 does not, 1 could not run); the backend calls it at upload.
3. **Stage 1, pure code** (`ingestion/extract.py`, `strataiq-studio drawing-to-spec file`): parse, pre-flight, rebase to a local datum (core or bounding-box centre in plan, the lowest walkable storey in height, so georeferenced world coordinates land at (0, 0, 0)), then write `drawing_spec.md` and `floorplan.json` (key `drawing_spec` is the exact machine twin, one plan level per walkable storey).
   - **IFC** (`ifc_parser.py`, `ifcopenshell`): exactly one `IfcBuilding`; storeys sorted by elevation, heights from the next storey (the top one from its tallest element). Walls (`IfcWall`/`IfcWallStandardCase`) become centrelines from the plan footprint's minimum rotated rectangle with measured thickness, base and height; doors and windows (`OverallWidth`, sill and head, host wall via `IfcRelFillsElement`/`IfcRelVoidsElement`); spaces (`IfcSpace` footprints, `LongName`); slabs; stairs, columns and curtain walls as oriented footprints; `IfcElementQuantity` values converted to SI with the project units; `IfcPropertySet`s; CRS (`IfcProjectedCRS`/`IfcMapConversion`) and true north. A storey with spaces and walls is walkable; units are `IfcZone` groups, else one outline per walkable storey.
   - **DXF/DWG** (`dxf_parser.py`): after the conformance gate each layer's role decides which geometry feeds which stage (walls from wall layers, door swings from door layers, glazing from window layers, room names from annotation layers); `parse_dxf` without a role mapping falls back to geometry alone. It maps to one derived storey (3.0 m, walls use the design height). DWG is converted locally with the ODA File Converter or LibreDWG `dwg2dxf`.
   - **The spec** (`spec_models.py`, schema version 2): ISO 19650 information-container header (container id, source SHA-256, schema version, units, datum origin, coordinate reference), ISO 16739-1 hierarchy (`IfcProject -> IfcSite -> IfcBuilding -> IfcBuildingStorey -> IfcSpace`), element schedule, walls, openings, slabs, elements, rooms, units, topology (which spaces each door and window joins), quantities, property sets, annotations, warnings and notes. The Markdown is a deterministic, lossless rendering; the personas get it with layers, BIM tables and the twin dropped first when it is over budget.
   - **Pre-flight**: no walls, no rooms/spaces, no dwelling outline or no door on a walkable storey is a `PreflightFailedError` naming what is missing and what was found.
4. **Stage 2, Code Mode**: the five personas design through the guarded SDK (scene summary lists one level per storey). `geometry/compiler.py` compiles `scene.glb` with one node per walkable storey (`storey_node_<storey id>`, translated to its elevation): walls cut around openings using measured sill/head heights when the source has them, IFC slabs as floors, stairs as steps, columns, curtain walls as glass, room ceilings, staged furniture and pick shells. `geometry/lighting.py` resolves the real-time lighting (interior lights for the entry storey; the viewers move them per floor).
5. **Stage 3, WebView** (`webview/exporter.py`): `walkable_showcase.html` embeds the runtime, model and config; each floor has its own GLB node, colliders and bounds, tour stops switch floors, and unit cards show `A-101`-style codes per floor. `webview_runtime/` is the source (`npm install && npm run build` regenerates the committed bundle).
6. **Outputs**: `template_manifest.json` (v2, `levels[]` per walkable storey), `drawing_spec.md`, `floorplan.json`, `scene_plan.json`, `hitl_override_patch.json`, `lineage.json`, `scene.glb`, `walkable_showcase.html` in `bundles/tpl_<template id>/`, and a completion carrying `building {name, source_format, schema_version, storeys[]}` and unit shells with their floor numbers.

Loud failures: there are no fallbacks. A rejected source, a parse or pre-flight failure, a missing DWG converter, a missing or failing `claude` CLI, a persona without a valid script and an unreachable MLflow all fail the job with the exact cause.

Samples (only IFC4 passes the conformance gate; the other schemas parse but are rejected): `python scripts/generate_sample_ifc.py out.ifc --schema IFC2X3|IFC4|IFC4X3_ADD2 --storeys 2` (walls with door and window openings, spaces, slabs, a stair, columns, base quantities and property sets) and `python scripts/generate_sample_dxf.py out.dxf --variant 2bhk|typical|penthouse --units m|mm --origin X Y`.

## Deterministic quantity take-off

After conformance, `strataiq_studio.qto` classifies walls, slabs and roofs by a fixed decision tree and computes a Bill of Quantities with no AI: `engine.py` (orchestration), `classifiers.py`, `assemblies.py`, `formulas.py`, and the versioned rule table `qto/rules/qto-in-v1.yaml` (its id, version and SHA-256 go into `qto.json`, `drawing_spec.md` section 20, `floorplan.json` and `lineage.json`). Every item cites its formula and rule id. Invariants (0 ≤ net ≤ gross area, non-negative quantities, units m/m2/m3/kg/nos) and bad geometry raise `QuantityTakeoffError` naming the element ids; values the source lacks (DXF wall heights, opening sills, slabs) use rule-table defaults and are listed as assumptions, or refused with `strict=True`. Rule-table constants are recalled from IS 456 / IS 1200 / CPWD and not verified against the licensed text.
