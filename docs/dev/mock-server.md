# Mock Server for Local Development

The mock server is a local test server that mimics the DeepOrigin Platform API. It's useful for local development and testing without making real API calls to the platform.

## Overview

The mock server (`tests/mock_server/`) provides mock responses for all API endpoints used by the DeepOriginClient. It runs locally using FastAPI and uvicorn, and serves responses based on fixture data stored in `tests/fixtures/`.

### Architecture

The mock server is organized into routers, each handling a group of related endpoints:

| Router | File | Responsibilities |
|---|---|---|
| **data_platform** | `routers/data_platform.py` | Entity CRUD (proteins, ligands, including a batch create that models the platform's endpoint as the SDK understands it: see [Ligand batch create and search](#ligand-batch-create-and-search)), entity search (`offset` or `cursor`, with `meta.nextCursor` while more rows remain), result-explorer search |
| **tools** | `routers/tools.py` | Tool executions (list/get/cancel/confirm/run), clusters |
| **files** | `routers/files.py` | File upload/download |
| **entities** | `routers/entities.py` | Entity management |
| **billing** | `routers/billing.py` | Billing endpoints |
| **sse** | `routers/sse.py` | Gateway project event stream (`/sse/{org}/stream/{project}`) |

All routers share in-memory stores (dicts/lists) that are created in `MockServer.__init__` and passed into the router factory functions. This lets data flow between routers — for example, a tool execution in the tools router can inject records that are later visible via the data-platform router's result-explorer search.

**Proteins (local only):** `Protein.sync()` is wired through mock import-dataset
``register_protein`` to a single canonical row (`MOCK_CANONICAL_PROTEIN_ID`,
`tests/brd.pdb` fixture) so IDs stay stable under `--env local`. There is no
separate test module for the mock server; that behavior is exercised indirectly
by any local test that syncs a protein (e.g. the `registered_protein` fixture).

**SSE stream (local only):** `GET /sse/{org}/stream/{project}` sends a `retry:`
line, one `filters.dirty` frame naming every `filter=<id>=<pattern>` query
param, then closes. `Executions.wait_for_ingestion` reads the execution row on
connect, re-reads on that frame, and reconnects only if the row is still not
terminal, so a row that reads `DataIngesting` once (see `executions/search`)
resolves on the second read. While there is no row, the wait also reads the
tools-service run and ends if the run failed. The stream for project
`MOCK_SSE_DISABLED_PROJECT_ID` (`tests/mock_server/constants.py`) is refused
with 404, as on a gateway without SSE, to test that the wait warns and polls the
row instead.

**Protein import (local only):** an import-dataset `csv_path` run whose mapper targets `proteins.*`, as `projects.sync_proteins` sends, is ingested at submit (`_ingest_import_dataset_protein_csv` in `routers/tools.py`). Rows are read through the mapper's `proteins.<field>` keys, with header keys and cells stripped as the import tool does. A CSV with no rows ends the run `Failed` with a `statusReason`.

**Protein zip (local only):** with `protein_zip_path`, a row's `file_path` names a file in the uploaded zip, mirroring import-dataset 4.x (`_protein_zip_entries` and `_register_zip_protein` in `routers/tools.py`):

- Zip entries are matched by file name at any depth; the first match wins.
- Registrations are cached by that file name, so rows naming the same file share one protein. This is why `build_protein_bundle` gives every entry a unique internal name.
- Each file is stored at `entities/proteins/<sha256><ext>`. A project protein with the same content is reused and keeps its name. The mock hashes file bytes where the tool hashes coordinates.
- A missing file, or one without `ATOM`/`HETATM` lines, loses its `file_path` silently. The row is still imported as a protein with only its name, and the run ends `Completed`, as the tool does on dev.

Covered by `tests/test_protein_folder_import_local.py`.

**Pose registration (local only):** `PoseSet.sync()` runs a synchronous
import-dataset `process_sdf` with `register_poses`, waits on
`client.executions.wait_for_ingestion`, then reads the run's pose rows from
result-explorer once. The mock covers each step:

- The import mirrors its `jobOutputs["poses"]` into result-explorer, each row with
  an `id`, the run's `compute_job_id` and the SDF `record_index`. The run's
  data-platform row reads `DataIngesting` on the first `executions/search` and
  `Completed` after that.
- An SDF record named `MOCK_POSE_REGISTRATION_FAIL_NAME` (`routers/tools.py`)
  makes the run end `Failed` with `statusReason`
  `MOCK_POSE_REGISTRATION_FAIL_REASON` and no outputs. `executions/search` returns
  no row for it, as when a run fails before data platform records it.
- An SDF record named `MOCK_POSE_INGESTION_FAIL_NAME` lets the run complete while
  its data-platform row reads `Failed`.
- An SDF record named `MOCK_POSE_REJECTED_NAME` stays in `jobOutputs` but is left
  out of result-explorer while the run completes. This mimics the platform
  rejecting one record during storage and drives the short-count error.
- A synchronous import-dataset run whose inputs include `result_lane` is rejected
  with HTTP 400 unless the requested tool version is at least
  `IMPORT_DATASET_RESULT_LANE_MIN_VERSION` (`src/utils/constants.py`). This mirrors
  older import-dataset input schemas, which reject unknown keys. Pose registration
  sends `result_lane` only when the pinned version accepts it.

## Running the Mock Server

### Using in Tests

Pass `--env local` to pytest:

```bash
uv run pytest --env local
```

This starts a `MockServer` on port 4931 for the duration of the test session (see `conftest.py`). With `DO_ENV=local`, `DeepOriginClient` defaults to `http://127.0.0.1:4931` (same as the mock).

**Full platform locally (gateway on 6010):** set `DO_BASE_URL=http://127.0.0.1:6010` (and keep or set `DO_ENV=local` if inferred from URL). See `LOCAL_ENDPOINT_GATEWAY` in `src/utils/constants.py`.

The same tests can also run against a real environment:

```bash
uv run pytest --env dev
```

When `--env dev` is used, the mock server is **not** started and all requests go to the real platform API. This dual-mode design means the mock server must produce responses that are structurally identical to the real API — it is not a shortcut that skips validation.

**Live test project:** level-1 and integration tests against dev/staging/prod resolve a shared project by display name (`do-dd-client-tests`, see `tests/integration_project.py`). The canonical id is fetched from the platform at session start (create-if-missing via `projects.create`); it is not hard-coded. Set `DO_PROJECT_ID` to pin a different project without renaming. Local tests keep using the mock-only id `09DEFAULTPROJECT00`.

### Standalone Script

To run the mock server standalone for local development:

```bash
python tests/run_mock_server.py [PORT]
```

Where `PORT` is the port number to run the server on (default: 4931 via `make mock-server`).

Optional flags:

```bash
uv run python -m tests.run_mock_server --port 4931 --abfe-duration 30 --rbfe-duration 30
```

### RBFE progress tree (local)

While an RBFE execution is **Running**, the mock synthesizes a **v2 progress tree**
(matching dev's ``progressReport`` shape) instead of the legacy ``{"complete": N}``
bar. Stages follow ``platform-toolbox/tools/rbfe/workflow/workflow.yaml``:

1. ``prepare-inputs`` → ``run-konnektor`` (Skipped when absent from ``steps``) →
   ``build-pair-list`` → ``pair-pipeline`` per pair
2. Inside each pair: ``system-prep-task`` (Skipped for ``steps=["rbfe"]``) →
   ``resolve-prepared-system`` → ``rbfe-e2e-task``

Children **pop up** as the mock run advances. The simulation leaf ramps
``toolProgress.complete`` from 0 to 100 (not the legacy top-level ``complete`` key).
Pace the run with ``--rbfe-duration`` on ``run_mock_server`` (default **30s** for
standalone ``make mock-server``; pytest ``--env local`` keeps **5s** for speed).

Implementation: ``build_rbfe_progress_tree()`` and ``_get_rbfe_progress_report()`` in
[`tests/mock_server/routers/tools.py`](../../tests/mock_server/routers/tools.py).

## RBFE notebook (local)

The working RBFE notebook is
[`docs/notebooks/clean/rbfe-1-single-pair.ipynb`](../notebooks/clean/rbfe-1-single-pair.ipynb).
It runs against the mock when
``DO_ENV=local`` and the server is up:

```bash
make mock-server   # port 4931
```

Set `DO_ENV=local` in `.env` (and `JOB_WATCH_BLOCK=1` for `nbconvert --execute`), then open the notebook. Fixtures are under:

| Path | Purpose |
|------|---------|
| `tests/fixtures/executions/a5484958-059f-4b1b-ba2c-664adf23e8e8.json` | Preloaded succeeded RBFE execution (`RBFE.from_id`) |
| `tests/fixtures/result-explorer-rbfe-a5484958.json` | Result-explorer rows for that job |
| `tests/fixtures/user_logs-rbfe-a5484958.json` | User log rows injected after RBFE success |
| `tests/fixtures/files/tool-runs/a5484958-.../workflow-mock/binding_nohup.out` | Workflow log served at `tool-runs/{executionId}/workflow-mock/` |
| `tests/fixtures/deeporigin.rbfe/quotation-result.json` | Quote response for `deeporigin.rbfe` |
| `tests/fixtures/tool-runs/deeporigin.rbfe/result-template.json` | Injected ΔΔG row after confirm/watch |
| `tests/fixtures/tool-runs/deeporigin.system-prep/run-rbfe.json` | RBFE-mode system-prep (`ligand1` + `ligand2`) |

Integration coverage: `tests/test_rbfe_local.py` (`uv run pytest tests/test_rbfe_local.py --env local`).

## How Tool Executions Work

This is the most complex part of the mock server. When client code runs a tool (e.g., `Docking(protein=..., pocket=..., ligand=...).run()`, `PocketFinder(protein).run()`, or `Molprops(...).run()`), the following happens end-to-end. All runnable work goes through `client.executions.create()` and the mock's `POST /tools/{org}/tools/{tool_key}/{tool_version}/executions` route (`run_tool` in `routers/tools.py`).

### 1. Building the execution DTO

`run_tool` inspects the request body and the URL's `tool_key` and produces a tool execution DTO with `executionId`, `status`, `userInputs`, `jobOutputs`, `quotationResult`, `tool: {key, version}`, and `type: "ToolExecution"`. Like tools-service, it stores the request's `x-correlation-id` header as `correlationId` and the body's `session` on the execution, and the executions list honours a `correlationId` filter, so `executions.list(correlation_id=...)` finds a run by the id its create sent. The list also honours a `session` filter exactly: only executions whose stored session equals the filter are returned, and an execution created without a session is not returned for any session filter (`tests/test_run_identity_local.py::test_mock_session_filter_is_exact` pins it on the mock; the platform's own filter is not reproduced here). The generic quote path (`_create_execution_dto`, below) stores the request's `name`, as `_create_blocking_run_dto` does, so a run that names its executions can find them again by name. Several tool keys are special-cased:

- `deeporigin.docking` (single ligand, `sync=True`), `deeporigin.pocket-finder`, `deeporigin.system-prep`, `deeporigin.protein-prep` complete in one POST via `_create_blocking_run_dto` and inject their fixture-backed `jobOutputs` into the result-explorer pool. Protein Prep v2 branches on `inputs.action`: `recommend` loads `tool-runs/deeporigin.protein-prep/recommend.json`; `prepare` (or omitted action) loads `run.json`.
- `deeporigin.mol-props-protonation` returns deterministic `protonation_states` from the request inputs (`_build_protonation_execution`).
- `deeporigin.mol-props-*` (logd, logp, ames, …) hash the normalized request body and look up the recorded outputs at `tests/fixtures/tool-runs/{tool_key}/{body_hash}.json` (`_build_molprops_execution`). The fixture's per-ligand `jobOutputs` rows are re-keyed by the request's ligand IDs.
- `deeporigin.mol-props-combined` (`Molprops`) synthesizes per-ligand rows and a matching `quotationResult` (`_build_combined_molprops_execution`). When the request body includes `approveAmount: -1` (quote-only; `<= 0` also accepted), the mock clears `jobOutputs` and sets `status` to `Quoted`.
- `deeporigin.bulk-docking` (`approveAmount<=0`) loads `tests/fixtures/tool-runs/deeporigin.bulk-docking/quote.json` and scales the quotation by ligand count.
- `deeporigin.constrained-docking` (asynchronous) goes through the generic quote path, whose quotation the mock scales by ligand count and which finishes soon after a confirm, publishing pose rows for each of its ligands: see [Constrained docking runs](#constrained-docking-runs).
- `deeporigin.ligand-search` returns 30 mock hits per library whatever the query is. An `MCS` search of the REAL library returns a chain of structures; an `ECFP4` search returns the same chain in another order with its last third replaced by another scaffold, so the two modes overlap in 20 of 30 structures and each finds some the other does not. Each hit's `inchikey` is derived from its own structure, so one structure has one key whichever mode or library returned it. The fault `search_empty_modes` makes a mode of the REAL library return no hit, and leaves a catalog library alone.
- All other tool keys fall back to a generic `Quoted` execution DTO via `_create_execution_dto`, which keeps the request's `name`.

### 2. Request hashing for molprops fixtures

For `deeporigin.mol-props-*`, `_build_molprops_execution` normalizes the request body with `normalize_tool_execution_body` (strips IDs, `clusterId`, `tag`, `app`, `session`) and hashes it to find a fixture:

```
tests/fixtures/tool-runs/{tool_key}/{body_hash}.json
```

Because IDs are stripped before hashing, the same fixture handles different ligand IDs; the per-row `ligand_id` is patched in afterwards from the request's ligand inputs.

### 3. ID replacement in tool outputs

Some fixtures (docking, pocket-finder, system-prep) were recorded with whatever protein/ligand IDs existed at recording time, but in tests entities get fresh IDs every run. `_replace_ids_in_outputs` recursively walks the fixture's `jobOutputs` (or the legacy `functionOutputs` field on older fixtures) and rewrites any `protein_id` / `ligand_id` / `ligand1_id` value to match the IDs from the current request's `userInputs`.

### 4. Result-explorer injection

In production, when a tool execution completes, a message-queue flow writes structured outputs (pockets, poses, system, …) into a **result-explorer** table. Client code later queries this table to retrieve results — for example, `Docking.get_results()` calls `client.results.get_poses(compute_job_id=...)`, which searches the result-explorer.

The mock server emulates this with `_inject_result_explorer_records_from_outputs`. After a tool execution returns, it checks the `output_key_map`:

```{.python notest}
output_key_map = {
    "deeporigin.pocketfinder": ("pockets", "pocket"),
    "deeporigin.pocket-finder": ("pockets", "pocket"),
    "deeporigin.docking": ("poses", "pose"),
    "deeporigin.system-prep": ("system", "preparedsystem"),
    "deeporigin.protein-prep": ("protein", "preparedprotein"),
}
```

Each entry maps a tool manifest key to the `jobOutputs` field that should be mirrored into the shared result-explorer store and the `result_type` to tag those records with. Tool-specific helpers (`_inject_docking_tool_execution_results`, `_inject_pocketfinder_tool_execution_results`, `_inject_sysprep_tool_execution_results`, `_inject_protein_prep_tool_execution_results`) load the same fixture shapes and call this generic injector.

**When adding a new tool**, extend `output_key_map` and any tool-specific injectors in `routers/tools.py` so downstream queries (e.g., `Pocket.from_result`, `Docking.get_results()`) can find the records.

### 5. Result-explorer queries

When client code queries results (e.g., `client.results.get_poses(compute_job_id=...)`), it hits the data-platform router's `result-explorer/search` endpoint. This applies `_apply_eq_filters`, which checks filter values against both top-level record fields **and** nested `data` fields. Since the injected records store tool outputs under `data`, a filter like `protein_id: {eq: "abc123"}` matches `record["data"]["protein_id"]`.

### End-to-end example: docking

Here's the full flow for `test_docking_run_lv2` in `tests/test_docking.py`:

```
1. registered_protein fixture
   → POST /data-platform/{org}/proteins  (creates protein, gets fresh ID)

2. registered_ligand fixture
   → POST /data-platform/{org}/ligands   (creates or syncs ligand)

3. Docking(protein=..., pocket=..., ligand=...).run()
   → POST /tools/{org}/tools/deeporigin.docking/{version}/executions
   → run_tool:
       a. build a Completed execution DTO via _create_blocking_run_dto
       b. _inject_docking_tool_execution_results loads the docking fixture,
          replaces protein_id/ligand_id, and pushes the "poses" rows into
          the result-explorer store

4. run() → get_results() → client.results.get_poses(compute_job_id=...)
   → POST /data-platform/{org}/result-explorer/search
       filter: {compute_job_id: {eq: "<executionId>"}, ...}
   → _apply_eq_filters matches the injected rows
   → returns the poses injected in step 3b (falls back to jobOutputs.poses)
```

### Constrained docking runs

An asynchronous `deeporigin.constrained-docking` execution is created `Quoted` when its request carries `approveAmount: -1`, and runs after `:confirm`. The mock covers the parts a caller that docks in batches depends on:

- **Quote.** The quotation is the price of one ligand times the number of ligands in the request (`qty` follows the count, as do the pricing records). The default price is the one of the quote fixture (`tests/fixtures/deeporigin.constrained-docking/quotation-result.json`), so a quote for one ligand is what the fixture holds. `MockFaults.docking_price_per_ligand` replaces the price of one ligand.
- **Duration.** A confirmed run completes 0.2 seconds after the confirm (the `deeporigin.constrained-docking` entry of the durations in `MockServer.__init__`), on the first read of the execution after that, so a test can wait for a batch.
- **Poses.** On completion the run publishes pose rows for the ligand ids of its own inputs (`userInputs.ligands`), not for one fixed ligand. Each ligand gets its best pose (`best_pose: true`) and one other pose. The `pose_score` of the best pose is a stable function of the ligand id between 5 and 15 (higher is better), the other pose scores 1.5 less, and `binding_energy` is the negative of the score (lower is better). Each row carries `ligand_id`, `protein_id`, `constrained: true`, `effort` and `ligand_smiles` when the input gave one, besides the fields of the fixture pose it copies. Every pose also names a `file_path` of its own, `docking/<protein>/<execution>/<ligand>-best.sdf` (or `-alt.sdf`), and the mock serves each of those paths with the bytes of the recorded pose, so a caller that downloads the chosen pose of each ligand cannot pass by reading one file for all of them. The run also publishes one reference-pose row, which has no `pose_score`, as a real run does, when its inputs name a reference pose file. The synchronous single-ligand path publishes its rows the same way.
- **Confirm.** A confirm moves a quoted run to `Running`, stores its `startedAt` and answers with the new status. It acts only on an execution that is still `Quoted`, so a confirm of an execution that is already running, finished or cancelled is refused with HTTP 403, the status the platform is expected to answer with; no run against it has confirmed this. The mock reads the status and then changes it without a lock, so two confirms that arrive at the very same moment could both pass. A quote that is cancelled before it is confirmed keeps its `startedAt` key, with the value `null`; whether the real platform does the same is not confirmed, so code that must tell a cancelled quote from a cancelled run should not rely on the key alone. The faults `docking_confirm_status_once` and `docking_confirm_noop_once` make one confirm go wrong, see below.
- **Create.** `docking_create_413_above` answers HTTP 413 to a create with more ligands than the limit, before anything is stored. `docking_create_timeout_once` stores the execution and then answers HTTP 504, once.
- **Input checks.** The tool checks every ligand when a request is created and rejects the whole request if one fails. The platform then stores the execution `Failed` before it is quoted, so it has no quotation, with a `statusReason` of the form `{code: "SubmissionFailed", message, detail: [problems]}`, and answers the create with it like any other create. Each problem has `type`, `title`, `status`, `detail` and `check_name`. `docking_preflight_reject_ligands` lists ligand ids or SMILES: a create that includes one of them is stored that way, with one `ligand_pdbqt_unsupported_elements` problem per listed ligand. As with the tool's own message for an unsupported element, the problem does not name the ligand, so a caller has to split the request to find it. `docking_preflight_reject_pocket` rejects every create with a problem that is not about a ligand (`input_entity_resolution`, whose message names the pocket), which splitting cannot help. `docking_preflight_skip_ligands` models a check the tool only enforces on a request of one ligand: a create of several ligands that holds a listed one is accepted and that ligand gets no pose, while a create of it alone is rejected with a `ligand_disconnected` problem whose message names it.
- **Ingestion.** As on the synchronous paths, the rows of a completed run are hidden until the data platform reports them ingested: the execution's data-platform row reads `DataIngesting` once and `Completed` after that, and the result search answers nothing for the run until a read has returned `Completed`. A caller that reads scores after `executions.wait` but without `executions.wait_for_ingestion` therefore finds no rows, as on dev, instead of finding them straight away. With `docking_ingestion_delay_s` above zero the window is that many seconds after the run's `completedAt` instead of one read, so a run that has ended is reported `DataIngesting` and its pose rows stay hidden for the whole delay.
- **Faults.** `docking_fail_ligands` leaves the listed ligands without any pose row while the run still completes. `docking_fail_execution_after` publishes rows for that many ligands (in input order, without the ones in `docking_fail_ligands`) and then ends the run `Failed` with a `statusReason`. `docking_free_dock_ligands` publishes the listed ligands with `constrained: false`. `docking_zero_pose_fail` makes the runs of the next N creates end `Failed` with a `statusReason` and no pose rows at all.

The result-explorer search behind these rows honours `ligand_id`, `compute_job_id` and `protein_id` with `eq` or `in`, and `best_pose` with `eq`. A request that gives `limit` gets at most 1,000 rows, and `meta.nextCursor` pages through the rest. When a search by `compute_job_id` with `eq` finds no row, the mock still falls back to the rows of the recorded fixtures that earlier tests rely on, but only when the filter has no `ligand_id`: a search that names its ligands gets exactly the rows that match, and none when they do not exist.

## Entity Stores and Fixtures

### In-memory stores

The mock server maintains in-memory dicts for proteins and ligands. These start empty for proteins (fresh registration every test run) and pre-populated for ligands (from SDF files and JSON fixtures).

### Ligand pre-population

`_load_ligand_fixtures` scans multiple sources on startup:

1. `src/data/brd/*.sdf` — package-data ligands
2. `tests/fixtures/ligands-brd-all.sdf`, `42-ligands.sdf`, `brd-7.sdf`
3. `tests/fixtures/ligand_*.json`

Ligand IDs are **deterministic** — derived from a SHA-256 hash of the canonical SMILES. This means the same ligand always gets the same ID across test runs, which is important for fixture matching.

### Ligand batch create and search

`POST /data-platform/{org}/ligands/batch/create` models the platform's endpoint as the SDK understands it. The behaviour below is that working model, read from the endpoint's schema and from how the SDK is written to survive it; it has not been checked against a live platform, so treat it as what the SDK assumes rather than as what the platform promises. Code that works against the mock is written for that assumption:

- The whole batch is checked before anything is stored. Two rows that are the same structure (same canonical form, project and variant) fail the request with HTTP 409 and store nothing. A structure the database cannot read is skipped without an error and is absent from the answer. An empty `rows` list is HTTP 400.
- A structure the project does not have yet is inserted with a new id (13 characters of the Crockford base32 alphabet), unless the row carries its own `id`. The row's `name`, `tags` and `project_id` are stored; a row without a `project_id` lands in the default mock project.
- A structure the project already has is merged. When the row changes the name or the tags, the ligand gets a new `version` with the new values (its id stays); when the row changes neither, the ligand is returned as it is.
- The answer lists the inserted records, then the updated ones, then the unchanged ones, each group in reverse input order, and `meta` counts `inserted`, `updated` and `already_existed`. It matches the rows neither in length nor in order, so code that binds ids by position or by count fails against the mock too. Rows are matched by the echoed `name`.
- A ligand that was deleted is matched like any other by a batch create of its structure, when the mock kept it (see the `soft_delete_ligands` switch under Faults): it comes back as its next version, with the name and tags of the row, and counts as updated. Without that switch a deleted ligand is gone, and the same structure is inserted again with a new id.
- The batch path is scoped by project. The single create and the update path share one index keyed only on the structure and the variant, and the batch create registers its inserts in it, so a single create or an update that collides with a batch-created ligand gets HTTP 409 even in another project. That asymmetry is the mock's, not a platform behaviour that was checked.

A ligand search with a `project_id` filter matches only the ligands of exactly that project. The pre-loaded ligands belong to the default mock project, so a project of your own starts empty. A `props` entry with the operator `in` can filter on the stored `smiles` column as well as on `canonical_smiles`. `select` is honoured for ligands, and `meta.nextCursor` pages through larger results. The mock clamps a page to 1 to 1,000 rows: a search that asks for more rows than that gets the first 1,000 of them and a `meta.nextCursor`. `search_ligands` follows that cursor, a plain `search` call does not, so a test whose call site asks for one large page sees only the first 1,000 rows here. The 1,000 is the limit the SDK assumes the platform has; the real one was not measured.

### Faults

`tests/mock_server/faults.py` defines `MockFaults`, a small dataclass of switches that make the mock behave in one chosen, unusual way, most of them by failing: the ligand registration endpoints, constrained docking runs, ligand searches and the execution listing. The mock runs in the same process as the tests, so a test changes a field and the next request sees it. All fields default to a falsy value, and with the defaults nothing changes. The `mock_faults` fixture in `tests/conftest.py` hands the shared instance to a test and resets it afterwards.

| Field | What it simulates |
|---|---|
| `registration_drop_canonical` | Structures (as sent, or in canonical form) that the database skips silently: not stored, not echoed, no error. |
| `registration_unechoed` | A number of records that are stored but left out of the answer, so the answer is shorter than what landed. |
| `registration_timeout_once` | The next batch create stores its rows and then answers HTTP 504, once: the request landed but its answer was lost. |
| `registration_status_once` | The next batch create answers with the given status without storing anything, once. |
| `registration_conflict_on_n_rows` | A batch with at least this many rows fails with HTTP 409 and stores nothing. |
| `canonicalizer_mismatch` | For the listed structures the database stores and returns another valid spelling of the molecule as its canonical form, so a search by the expected canonical form misses it. The stored `smiles` is kept. |
| `soft_delete_ligands` | Deleting a ligand keeps its record and marks it deleted, as a version of its own, instead of removing it. A batch create of the structure of a deleted ligand then matches it and brings it back as its next version, with the name and tags of the row, and a search that filters on `deleted: false` no longer returns it. |
| `docking_fail_ligands` | Ligand ids a constrained docking run publishes no pose rows for, although the run completes. |
| `docking_fail_execution_after` | A constrained docking run publishes poses for this many ligands and then ends `Failed`. |
| `docking_free_dock_ligands` | Ligand ids whose published poses carry `constrained: false`. |
| `docking_price_per_ligand` | The price of one ligand in the quote of a constrained docking run, in place of the fixture's. |
| `docking_create_413_above` | A constrained docking create with more ligands than this answers HTTP 413 and stores nothing: a request that is too large. |
| `docking_create_timeout_once` | The next constrained docking create stores its execution and then answers HTTP 504, once: the request landed but its answer was lost. |
| `docking_ingestion_delay_s` | Seconds after its end until a constrained docking run counts as ingested. Until then its data platform row reads `DataIngesting` and its pose rows cannot be read. Zero means no delay. |
| `docking_confirm_status_once` | The next confirm of a constrained docking execution answers with the given HTTP status without acting, once. |
| `docking_confirm_noop_once` | The next confirm of a constrained docking execution answers 200 with the execution still `Quoted`, once: a confirm that did not take effect. |
| `docking_zero_pose_fail` | The number of the next constrained docking creates whose runs end `Failed` with a `statusReason` and no pose rows at all. |
| `docking_preflight_reject_ligands` | Ligand ids or SMILES. A constrained docking create that includes one is stored `Failed` before it is quoted, with a `statusReason` that carries one problem per listed ligand, and is answered as an ordinary create response: the tool's input checks rejecting a whole request because of one ligand. |
| `docking_preflight_reject_pocket` | When true, every constrained docking create is stored `Failed` before it is quoted with a problem that is not about a ligand: a rejection that splitting the request cannot help. |
| `docking_preflight_skip_ligands` | Ligand ids the tool only blocks when the request holds one of them alone. A create of several is accepted and the ligand gets no pose; a create of that ligand alone is stored `Failed` with a `ligand_disconnected` problem that names it. |
| `search_empty_modes` | Similarity modes (`ECFP4`, `MCS`) for which a ligand search of the REAL library completes with no hit at all. |
| `listing_hidden_name_parts` | Texts that, when found in the name of an execution, leave it out of the tools execution list (`GET /tools/{org}/tools/executions`), while a read of the execution by id, and the data-platform execution search, still find it: a listing that lags behind the executions that exist. |

```{.python notest}
def test_registration_survives_a_lost_answer(mock_faults):
    mock_faults.registration_timeout_once = True
    ...
```

### Result-explorer pre-population

`_load_result_explorer_fixtures` loads any `tests/fixtures/result-explorer-*.json` files into the shared results store at startup. Tool executions then append to this same store at runtime.

## Configuring Your Client

To use the mock server with your code, configure the `DeepOriginClient` to point to the mock server URL:

```{.python notest}
from deeporigin.platform.client import DeepOriginClient

client = DeepOriginClient(
    token="test-token",  # Any token works with the mock server
    org_key="deeporigin",  # Use any org_key
    base_url="http://127.0.0.1:4931",  # Mock server URL (port 4931 for tests)
    env="local",
)
```

## Available Endpoints

The mock server implements the following endpoints:

- **Files API**: List, upload, download, and delete files. Listing a folder that isn't in `tests/fixtures/files` returns the files uploaded under it during the session (e.g. `imports/staging`).
- **Tools API**: List tools and tool definitions
- **Executions API**: List, get, cancel, confirm, and create tool executions
- **Clusters API**: List available clusters
- **Entities API**: Entity management (delete)
- **Data Platform API**: Entity CRUD (proteins, ligands), result-explorer search
- **Billing API**: Billing endpoints
- **SSE stream**: Gateway project stream that marks requested filters dirty once, then closes
- **Health Check**: `/health` endpoint

## Extending the Mock Server

### Adding a new tool

1. Record a fixture by running the tool against `--env dev` and saving the response as `tests/fixtures/tool-runs/{tool_key}/{body_hash}.json` (or `run.json` / `quote.json` for tools that don't hash by request body).
2. If the tool produces structured outputs that need to be queryable via result-explorer, add an entry to `output_key_map` in `_inject_result_explorer_records_from_outputs` (`tests/mock_server/routers/tools.py`) and a small injector helper for that tool.
3. Run the test with `--env local` to verify.

### Adding a new entity endpoint

1. Add a route handler to the appropriate router in `tests/mock_server/routers/`
2. Optionally add fixture files in `tests/fixtures/` if you need realistic data
3. Use `load_fixture()` to load JSON fixtures

### Adding a new router

1. Create a new file in `tests/mock_server/routers/`
2. Define a `create_*_router()` factory function that accepts shared state
3. Include the router in `MockServer._setup_routes()` in `server.py`

## Limitations

- Authentication is not validated (any token works)
- File storage is in-memory and lost when the server stops
- Tool executions return pre-recorded fixtures, not computed results
- Rate limiting and other production features are not implemented

### Execution listing simplifications

The executions list always sorts by `createdAt` descending and ignores the
`order` query parameter, so a test cannot show on the mock what a client's
explicit order buys it. It also fills in `startedAt`, `completedAt`,
`billingTransaction` and `quotationResult` as `null` when a recorded fixture
lacks them (`_normalize_execution`). The recorded DTOs are not uniform: the
execution captures under `tests/fixtures/tool-runs`, the `Quoted` execution
`tests/fixtures/executions/abfe9819-4204-474e-af9f-c92a7f20a9cc.json` and the
`Failed` one `tests/fixtures/executions/rbfe-v2-progress-tree.json` carry no
`startedAt`, `completedAt` or `billingTransaction` key at all, while the two
protein-prep execution fixtures carry `quotationResult` as an explicit `null`
and the constrained-docking one has neither `billingTransaction` nor
`quotationResult`. No capture of a cancelled execution exists, so what the
platform sends for one is not shown here. Code that reads those fields
therefore has to treat a missing key and a null the same way, and a unit test is
the place to cover the shape the mock does not produce.

### Enumerator simplifications

The enumerator mock reproduces the shape of the served tool, not its chemistry.
It follows the tool where a test could otherwise pin a promise the tool does not
make: a run returns `target_count` products whenever the parent has that many,
and all of them when it has fewer, `cap_hit` is true only when more products
were reachable than were asked for and the surplus was dropped (an exact fit and
a run that used up the products are both false), a `REACTION` run on a single
site keeps its partners in a fixed order whatever the seed, and an unset seed is
derived from the execution id rather than collapsed into seed 0. It still
differs from the tool in these ways:

- Products are fragments bolted onto the parent, not CReM matched molecular
  pairs or catalogue building blocks, and the pool is capped at
  `MOCK_ENUMERATOR_AVAILABLE_PRODUCTS`, so a request for more than that is how a
  test gets a short result
- The served tool can fall short of the count even when its library holds more,
  because it draws a bounded number of candidates before it removes duplicates;
  the mock never falls short while its pool lasts
- `AVAILABLE_REACTIONS` sites are synthesized from the parent SMILES, and a
  `REACTION` request is not checked against them

For production use, always use the real DeepOrigin Platform API.
