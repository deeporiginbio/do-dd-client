"""this module contains constants used in the rest of this library"""

from types import MappingProxyType

from beartype.typing import Literal

number = int | float

ENVS = Literal["dev", "prod", "staging", "local"]

LOCAL_ENDPOINT_GATEWAY = "http://127.0.0.1:6010"
"""Platform API gateway when running the full stack locally (use via ``DO_BASE_URL``)."""

LOCAL_ENDPOINT_MOCK = "http://127.0.0.1:4931"
"""Default base URL for ``DO_ENV=local`` (API mock server; ``make mock-server``)."""

LOCAL_ENDPOINT_DEFAULT = LOCAL_ENDPOINT_MOCK
"""Deprecated alias for ``LOCAL_ENDPOINT_MOCK``. Use ``LOCAL_ENDPOINT_MOCK`` or ``LOCAL_ENDPOINT_GATEWAY``."""

API_ENDPOINT = {
    "prod": "https://api.deeporigin.io",
    "staging": "https://api.staging.deeporigin.io",
    "dev": "https://api.dev.deeporigin.io",
    "local": LOCAL_ENDPOINT_MOCK,
}


DEFAULT_SEARCH_PAGE_SIZE = 100
"""Default per-request page size for paginated search (entities / results).

:meth:`~deeporigin.platform.results.Results.get` uses this when ``page_size``
is omitted."""

ENTITY_SEARCH_TIMEOUT_SECONDS = 60.0
"""HTTP timeout (seconds) for data-platform entity search requests.

Some filter combinations (e.g. ``molecular_weight`` range on ligands) can take
longer than the client's default 10s read timeout on dev and staging."""

LIGAND_MOLPROPS_SET_FIELDS: frozenset[str] = frozenset(
    (
        "molecular_weight",
        "hbond_donor_count",
        "hbond_acceptor_count",
        "rotatable_bond_count",
        "tpsa",
        "rule_of_5_violations",
        "sa_score",
        "log_p",
        "log_d",
        "log_s",
        "has_pains",
        "pains_fragments",
    )
)
"""Ligand ``set`` fields computed by molprops; not writable on create/update."""

RESULT_EXPLORER_CANONICAL_SORT_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "created_at",
        "updated_at",
        "modified_by",
        "deleted",
        "project_id",
        "execution_id",
        "tool_id",
        "tool_key",
        "tool_version",
        "measured_at",
        "ligand_canonical_id",
        "protein_canonical_id",
        "result_table_name",
        "compute_job_id",
        "execution_name",
        "tool_name",
    }
)
"""Scalar result-explorer columns that support cursor pagination in ``sort``.

Whole JSON payload columns such as ``data`` and ``parameters`` are excluded:
sorting by them requires offset pagination (same as nested tool-data keys).
"""

HTTP_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset((429, 500, 502, 503, 504))
"""HTTP status codes for which :class:`~deeporigin.platform.client.DeepOriginClient` retries requests."""

ENV_VARIABLES = {
    "access_token": "DO_AUTH_TOKEN",
    "org_key": "DO_ORG_KEY",
    "env": "DO_ENV",
    "base_url": "DO_BASE_URL",
    "project_id": "DO_PROJECT_ID",
}

UFA_PROVIDER = "ufa"
"""Provider identifier for UFA (Unified File Access) storage."""

PROJECTS_UNAVAILABLE_TITLE = "Projects unavailable"
"""Title for errors when ``DeepOriginClient.projects`` is missing."""

PROJECTS_UNAVAILABLE_DETAIL = (
    "DeepOriginClient was created without platform projects support."
)
"""Detail message when the client has no projects API."""

ENTITIES_UNAVAILABLE_TITLE = "Entities unavailable"
"""Title for errors when ``DeepOriginClient.entities`` is missing."""

ENTITIES_UNAVAILABLE_DETAIL = "DeepOriginClient was created without entities support."
"""Detail message when the client has no entities API."""

SYSPREP_NO_OUTPUT_PATHS_MSG = (
    "System preparation did not return output paths. "
    "The tool execution may have failed or returned an unexpected format."
)
"""Used by ``SystemPrep.run`` / ``get_results`` when output paths are missing."""

PREPARED_PROTEIN_STAMP_LINE = "REMARK  99 DO_PREPARED"
"""Canonical PDB REMARK line marking a Prepared Protein (file-borne stamp).

Written by Protein Prep before UFA upload. Downstream tools skip AUTO protein
cleanup when this token is present. CLI writers must preserve it."""

PREPARED_PROTEIN_CIF_STAMP_KEY = "_deeporigin.prepared"
"""mmCIF data item name for the Prepared Protein stamp."""

PREPARED_PROTEIN_CIF_STAMP_VALUE = "DO_PREPARED"
"""Value of :data:`PREPARED_PROTEIN_CIF_STAMP_KEY` (same token as the PDB remark)."""

PREPARED_PROTEIN_CIF_STAMP_LINE = "_deeporigin.prepared     DO_PREPARED"
"""Canonical mmCIF line marking a Prepared Protein (file-borne stamp)."""

PROTEIN_PREP_PDB_ID_PATTERN = r"^[A-Za-z0-9]{4}$"
"""JSON Schema pattern for Protein Prep ``pdb_id`` (loop-modelling templates)."""

PROTEIN_PREP_DISPLAY_NONE = "(none)"
"""Display value for unavailable Protein Prep configuration."""

PROTEIN_PREP_NO_OUTPUT_PATHS_MSG = (
    "Protein preparation did not return a prepared protein id. "
    "The tool execution may have failed or returned an unexpected format."
)
"""Used by ``ProteinPrep.get_results`` when the prepared protein id is missing."""

PROTEIN_PREP_PDB_ID_REQUIRED_MSG = (
    "pdb_id is required when preparing with loop modelling. "
    "Pass pdb_id= as a 4-character PDB identifier, or set protein.pdb_id. "
    "To skip loop modelling, pass model_missing_loops=False."
)
"""Used by ``ProteinPrep`` when prepare + loops-on is missing ``pdb_id``."""

PROTEIN_PREP_NO_RECOMMENDATION_MSG = (
    "Protein Prep did not return a recommendation. "
    "The recommendation operation may have failed or returned an unexpected format."
)
"""Used by ``ProteinPrep.recommend`` when the inventory is missing."""

PROTEIN_PREP_RECOMMEND_NOT_PREPARE_MSG = (
    "This historical ProteinPrep execution contains a recommendation and did "
    "not produce a prepared protein. Inspect the recommendation property."
)
"""Used by ``ProteinPrep.get_results`` on a recommend execution."""

PROTEIN_PREP_RUN_REQUIRES_NOVEL_START_MSG = (
    "run() cannot block on novel pocket finding (workflow path). "
    "Use start() when find_pockets='novel'."
)
"""Used by ``ProteinPrep.run`` when ``find_pockets`` is ``novel``."""

PROTEIN_PREP_REGISTERED_PROTEIN_REQUIRED_MSG = (
    "Prepare requires a registered protein. Call Protein.sync() or assign "
    "protein.id before run() or start()."
)
"""Used when prepare is submitted without ``protein.id`` (protein-prep v11)."""

PROTEIN_PREP_POCKETS_EXCLUDED_MSG = (
    "This ProteinPrep execution did not request pockets. Configure "
    "find_pockets='novel' or 'from-crystal-ligand' before start() to include Pocket Finder."
)
"""Used by ``ProteinPrep.get_pockets`` when ``pocket`` was not configured."""

PROTEIN_PREP_COMPONENT_KINDS: frozenset[str] = frozenset(
    {"chain", "ligand", "cofactor", "water"}
)
"""Valid Protein Prep Component ``kind`` values for table filters and keep/skip."""

PROTEIN_PREP_RECOMMENDATION_COLUMNS: tuple[str, ...] = (
    "id",
    "kind",
    "subtype",
    "label",
    "recommendation",
    "decision",
    "reason",
    "evidence",
)
"""Column order for the Protein Prep Recommendation view DataFrame."""

PROTEIN_PREP_KEEP_SKIP_EMPTY_MSG = (
    "{method}() requires component IDs or keyword filters."
)
"""Used when ``keep()`` / ``skip()`` are called with no ids and no matchers."""

PROTEIN_PREP_KEEP_SKIP_MIXED_MSG = "Pass component IDs or keyword filters, not both."
"""Used when ``keep()`` / ``skip()`` receive both positional ids and matchers."""

PROTEIN_PREP_DATAFRAME_ID_COLUMN_MSG = "DataFrame must include an 'id' column."
"""Used when ``keep()`` / ``skip()`` receive a DataFrame without ``id``."""

PROTEIN_PREP_SUBTYPE_REQUIRES_RECOMMENDATION_MSG = (
    "subtype= requires a recommendation. Call recommend() first."
)
"""Used when ``keep()`` / ``skip()`` filter by subtype without analyzer evidence."""

BOOTSTRAP_5_CSS_CDN_URL = (
    "https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css"
)
"""Bootstrap 5 stylesheet URL for self-contained HTML fragments (e.g. notebook cards)."""

DOCKING_RESULTS_DATAFRAME_COLUMNS: tuple[str, ...] = (
    "ID",
    "protein ID",
    "ligand ID",
    "pocket ID",
    "binding energy",
    "pose_score",
    "best_pose",
)
"""Column order for :meth:`deeporigin.drug_discovery.docking.Docking.get_results`."""

TOOL_EXECUTION_POST_TIMEOUT_SECONDS = 600.0
"""HTTP timeout (seconds) for POST ``/tools/.../executions`` (quote and run).

600s aligns with typical server-side ``timeoutSeconds`` for tool workloads such
as molprops and protonation, where synchronous executions can take longer than
the client's default short timeout."""

TOOL_EXECUTION_CORRELATION_HEADER = "x-correlation-id"
"""Request header carrying a create call's correlation id, which the gateway
forwards to tools-service (see ``Executions.list``'s ``correlation_id``)."""

TOOL_EXECUTION_RECOVERY_POLL_SECONDS = 5.0
"""Seconds between reads while recovering a create whose response was lost."""

TOOL_EXECUTION_RECOVERY_LOOKBACK_SECONDS = 1800.0
"""Slack (seconds) added to the create budget for the recovery lookup window.

The lookup filters on ``createdAt`` only to bound the scan (the correlation id
is unique), so the window is wide enough to absorb client clock skew."""

QUOTE_APPROVE_AMOUNT = -1
"""``approveAmount`` value sent when ``quote=True``.

Must be negative: tools-service auto-confirm is inclusive
(``priceTotal <= threshold``), so ``0`` still dispatches free quotes. Matches
MCP/pipeline after DDOS-7765 / platform PR #6769.
"""

EXECUTION_LIST_ORDER_CREATED_DESC = "createdAt desc"
"""Tools-service ``order`` query value for most-recently-created executions first."""

TOOL_EXECUTION_GET_ACCEPT_HEADER = "application/json;v=2.0"
"""Accept header for tools-service ``GET .../executions/{id}`` (v2 execution DTO)."""

TOOL_DEFINITIONS_LIST_ACCEPT_HEADER = "application/json;v=2.0"
"""Accept header for tools-service ``GET /protected/tools/definitions`` (v2: ``{count, data}``)."""

TOOL_DEFINITIONS_LIST_PAGE_SIZE = 1000
"""Rows per request when :meth:`deeporigin.platform.tools.Tools.list` pages the v2 list."""

DATA_PLATFORM_INGESTION_TIMEOUT_SECONDS = 3600.0
"""Default overall timeout (seconds) for
:meth:`deeporigin.platform.executions.Executions.wait_for_ingestion`."""

SYNC_RUN_INGESTION_TIMEOUT_SECONDS = 300.0
"""Longest (seconds) a sync ``run()`` waits for data platform to ingest its results.

Ingestion usually ends a second or two after the tool returns, so a wait this
long means it is stuck; ``run()`` then warns and loads what it can."""

IMPORT_DATASET_PROTEINS_DATABASE_KEY = "deeporigin.attributes_catalog"
"""import-dataset ``database_key`` sent with a protein folder import."""

IMPORT_DATASET_PROTEINS_DATABASE_VERSION = "1.0.0"
"""import-dataset ``database_version`` sent with a protein folder import."""

PROTEIN_IMPORT_FAILED_TITLE = "Protein import failed"
"""Error title raised when a protein folder import does not complete successfully."""

PROTEIN_SEARCH_PAGE_SIZE = 500
"""Page size used to read a project's proteins after a protein folder import."""

PROTEIN_STRUCTURE_SUFFIXES = (".pdb", ".cif", ".mmcif", ".ent")
"""File extensions (lowercase) a protein folder import accepts. import-dataset
parses ``.cif`` and ``.mmcif`` as mmCIF and everything else as PDB."""

PROTEIN_FILES_REJECTED_TITLE = "Protein files can't be imported"
"""Error title raised when local protein files fail checks before upload."""

PROTEIN_FOLDER_CSV_MAPPER = [
    {"field": "protein_name", "json-path": "proteins.protein_name"},
    {"field": "file_path", "json-path": "proteins.file_path"},
]
"""import-dataset ``mapper`` for the CSV a protein folder import writes: one row
per file, naming the protein and the file's entry in the uploaded zip."""

SSE_CONNECT_TIMEOUT_SECONDS = 10.0
"""Connect, write and pool timeout (seconds) when opening a gateway SSE stream,
capped by the stream's read timeout (itself capped by the time left)."""

SSE_MAX_READ_TIMEOUT_SECONDS = 60.0
"""Longest a gateway SSE stream may stay silent before it is treated as dead.

The SSE service sends a heartbeat comment every 25s by default, so a stream
that misses two of them is reconnected rather than waited on."""

DATA_PLATFORM_INGESTION_SWEEP_SECONDS = 90.0
"""Longest (seconds) :meth:`deeporigin.platform.executions.Executions.wait_for_ingestion`
goes without re-reading the execution row while its SSE stream is open.

Every read, whether woken by the SSE stream or not, pushes the next sweep back
by this much. The sweep only fires when no frame arrives, which covers a missed
or unpublished frame."""

DATA_PLATFORM_INGESTION_POLL_SECONDS = 2.0
"""Interval (seconds) at which
:meth:`deeporigin.platform.executions.Executions.wait_for_ingestion` polls the
execution row while its SSE stream is closed, dropped or refused."""

SSE_RECONNECT_BACKOFF_SECONDS = 1.0
"""First pause (seconds) before reopening a gateway SSE stream that closed,
dropped, or was refused with a retryable status. Doubles with each consecutive
failure up to ``SSE_RECONNECT_MAX_BACKOFF_SECONDS``, is jittered between half
and all of that, and is capped by the time left before the caller's deadline."""

SSE_RECONNECT_MAX_BACKOFF_SECONDS = 30.0
"""Ceiling (seconds) on the doubling SSE reconnect pause."""

SSE_STABLE_CONNECTION_SECONDS = 30.0
"""How long (seconds) a gateway SSE stream must stay open before its close no
longer counts as a failure.

Opening is not the same as working: a stream that is accepted and then dropped
straight away keeps the reconnect pause growing instead of resetting it. The
SSE service heartbeats every 25s, so a stream that held this long has carried
at least one heartbeat."""

SSE_RETRYABLE_STATUS_CODES: frozenset[int] = HTTP_RETRYABLE_STATUS_CODES | {404, 409}
"""Stream-open statuses that are reconnected on rather than raised.

404 means the gateway has no SSE route (SSE disabled or not deployed); the
wait polls the row instead, as Studio's SSE provider falls back to polling.
409 is the SSE service's per-user, per-project connection cap. 401 and 403
still raise: polling would hit the same refusal."""

TOOL_KEY_PREFIX = "deeporigin."
"""Platform tool-key prefix omitted in compact display (e.g. user log tables)."""

MOLPROPS_PROPERTY_KEYS: frozenset[str] = frozenset(
    (
        "hbond_acceptor_count",
        "hbond_donor_count",
        "logd",
        "logp",
        "logs",
        "molecular_weight",
        "pains",
        "rotatable_bond_count",
        "rule_of_5_violations",
        "sa_score",
        "tpsa",
        "fraction_csp3",
    ),
)
"""Allowed ``inputs.molprops`` keys for ``deeporigin.mol-props-combined``."""

MOLPROPS_DEFAULT_PROPERTIES: frozenset[str] = MOLPROPS_PROPERTY_KEYS
"""Default property set for :class:`~deeporigin.drug_discovery.molprops.Molprops` (full tool enum)."""

ADMET_EXECUTION_TIMEOUT_SECONDS = 900.0
"""HTTP timeout (seconds) for ``deeporigin.admet-properties`` sync runs.

Cold-start model loading in the admet-now served image can exceed the default
600s POST timeout."""

INLINE_LIGAND_CAP = 100
"""Max ligands sent inline in tool ``inputs.ligands``.

Matches the platform Inline ligand cap on admet-properties 2.x, metabolism,
docking 4.x and secondary-pharma 3.x. Larger batches upload a Ligand list file
and pass ``ligands_file`` (see :mod:`deeporigin.drug_discovery.ligand_list_file`)."""

ADMET_WORKFLOW_LIGAND_THRESHOLD = 101
"""Ligand count at which ``Admet.run()`` must use ``start()`` instead.

``run()`` supports at most :data:`INLINE_LIGAND_CAP` ligands (sync served).
At or above this threshold (101+), use ``start()`` then ``wait()`` / ``watch()``."""

ADMET_LIGAND_LIST_UPLOAD_PREFIX = "admet-properties/ligand-lists/"
"""UFA prefix for Admet bulk Ligand list JSON uploads."""

ADMET_RESULT_EXPLORER_PAGE_SIZE = 1000
"""Page size when paging Admet ``admetproperty`` rows from result-explorer."""

ADMET_MIN_BATCH_SIZE = 50
"""Smallest ``batchSize`` (ligands per workflow pod) admet-properties accepts."""

METABOLISM_WORKFLOW_LIGAND_THRESHOLD = 30
"""Ligand count at which ``Metabolism.run()`` must use ``start()`` instead.

Matches platform preflight routing: batches at or above this size run as
workflows. ``run()`` raises for ``len(ligands) >=`` this value; use
``start()`` then ``wait()`` / ``watch()``."""

METABOLISM_EXECUTION_TIMEOUT_SECONDS = 900.0
"""HTTP timeout (seconds) for ``deeporigin.metabolism`` sync runs.

Cold-start loading of the DOSOM ensemble can exceed the default 600s POST
timeout."""

LIGAND_ID_QUERY_BATCH_SIZE = 500
"""Max ligand ids per result-explorer ``ligand_id`` ``in`` filter.

Used by tool ``fetch_*`` lookups and the Metabolism already-scored preflight
(matches the toolbox MetabolismMolecule skip-filter batch size).
"""

EXECUTION_ID_QUERY_BATCH_SIZE = 200
"""Max execution ids per result-explorer ``compute_job_id`` ``in`` filter.

A run split into shards has one execution per shard, so a read that names them
all would otherwise send a filter that grows with the run.
"""

METABOLISM_RESULT_EXPLORER_PAGE_SIZE = 1000
"""Per-request page size for Metabolism result-explorer fetches.

Site rows are flat (every atom × CYP isoform), so large ligands can require
many sequential HTTP round-trips when the platform page size is 100."""

SECONDARY_PHARMA_RESULT_EXPLORER_PAGE_SIZE = 1000
"""Per-request page size for Secondary Pharmacology result-explorer fetches.

Panel results are one row per ligand × panel protein × method, so a ligand
carries as many rows as the panel has members."""

JOB_WATCH_BLOCK_ENV = "JOB_WATCH_BLOCK"
"""Env var for blocking :meth:`~deeporigin.drug_discovery.notebook_watch_mixin.NotebookWatchMixin.watch`.

When set to a truthy value (``1``, ``true``, ``yes``, ``on``), ``watch()`` blocks the
notebook cell until the execution reaches a terminal state. Used by doc notebook CI
(``scripts/build_docs.sh``) and ``nbconvert --execute``."""

PROGRESS_TREE_DISPLAY_ACRONYMS: frozenset[str] = frozenset({"abfe", "rbfe"})
"""Workflow step tokens uppercased in progress-tree node labels (e.g. RBFE, ABFE)."""

ENUMERATOR_JOB_TYPES: frozenset[str] = frozenset(
    {"SCAFFOLD", "ANALOGUE", "AVAILABLE_REACTIONS", "REACTION"}
)
"""Valid ``job_type`` values for ``deeporigin.enumerator``.

``SCAFFOLD`` and ``ANALOGUE`` are the two CReM matched-molecular-pair (MMP)
flavors; ``AVAILABLE_REACTIONS`` discovers named-reaction sites; ``REACTION``
enumerates products against the Enamine fragment library."""

ENUMERATOR_MMP_JOB_TYPES: frozenset[str] = frozenset({"SCAFFOLD", "ANALOGUE"})
"""``job_type`` values that run CReM MMP enumeration (require ``replace_ix``)."""

ENUMERATOR_RADIUS_MIN = 1
"""Minimum CReM environment ``radius`` accepted by the enumerator (MMP modes)."""

ENUMERATOR_RADIUS_MAX = 5
"""Maximum CReM environment ``radius`` accepted by the enumerator (MMP modes)."""

ENUMERATOR_MAX_FRAGMENT_SIZE_MIN = 1
"""Minimum ``max_fragment_size`` accepted by the enumerator (MMP modes)."""

ENUMERATOR_MAX_FRAGMENT_SIZE_MAX = 15
"""Maximum ``max_fragment_size`` accepted by the enumerator (MMP modes)."""

ENUMERATOR_MAX_REACTION_SITES = 16
"""Maximum number of ``reaction_sites`` accepted per REACTION enumeration."""

ENUMERATOR_TARGET_COUNT_MIN = 1
"""Minimum ``target_count`` (cap on returned products) the enumerator accepts."""

ENUMERATOR_TARGET_COUNT_MAX = 10_000
"""Maximum ``target_count`` (cap on returned products) the enumerator accepts."""

ENUMERATOR_SEED_MIN = 0
"""Minimum sampling ``seed`` the enumerator accepts."""

ENUMERATOR_SEED_MAX = 4_294_967_295
"""Maximum sampling ``seed`` the enumerator accepts (an unsigned 32-bit integer)."""

ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION = "1.1.27"
"""Oldest enumerator release that accepts ``target_count`` and ``seed``.

Older releases do not declare these inputs and refuse a request that carries
them. The SDK cannot gate on this by itself: its default tool version is a bare
major, which the platform resolves to the newest registered release of that
major, so what a given environment accepts depends on what is registered
there. A full version that the caller pins is sent as given, and the release it
names has to be at least this one."""

ENUMERATOR_RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    "row_id",
    "smiles",
    "parent_smiles",
    "enumeration_mode",
    "parent_ligand_id",
    "job_type",
    "replace_ix",
    "radius",
    "max_fragment_size",
    "reaction_id",
    "reactant_role",
    "atom_indices",
    "building_block_id",
)
"""Base column order of the enumerator ``results.csv`` (before RDKit descriptors)."""

ENUMERATOR_RDKIT_DESCRIPTOR_COLUMNS: tuple[str, ...] = (
    "molecular_weight",
    "hbond_donor_count",
    "hbond_acceptor_count",
    "logp",
    "tpsa",
    "rotatable_bond_count",
)
"""RDKit descriptor columns appended to the enumerator ``results.csv``."""

ENUMERATOR_AVAILABLE_REACTIONS_COLUMNS: tuple[str, ...] = (
    "reaction_id",
    "reaction_name",
    "reactant_role",
    "atom_indices",
)
"""Column order for the DataFrame built from AVAILABLE_REACTIONS ``jobOutputs``."""

LIGAND_SEARCH_LIBRARIES: frozenset[str] = frozenset({"enamine_real_synthons", "onepot"})
"""Libraries ``deeporigin.ligand-search`` can search.

``enamine_real_synthons`` searches Enamine REAL combinatorial space. ``onepot``
queries the Onepot service, which is operated by a third party."""

LIGAND_SEARCH_THIRD_PARTY_LIBRARIES: frozenset[str] = frozenset({"onepot"})
"""Libraries whose search sends the query structure outside Deep Origin.

Selecting one of these is an explicit caller decision: the query molecule leaves
Deep Origin's systems. None are selected by default."""

LIGAND_SEARCH_DEFAULT_LIBRARIES: tuple[str, ...] = ("enamine_real_synthons",)
"""Libraries searched when the caller does not choose any."""

LIGAND_SEARCH_MAX_LIBRARIES = 2
"""Maximum number of libraries accepted in one search."""

LIGAND_SEARCH_FINGERPRINTS: frozenset[str] = frozenset({"MCS", "ECFP4"})
"""Similarity methods accepted for ``enamine_real_synthons``.

``MCS`` scores maximum-common-substructure atom Tanimoto and reports a certified
lower bound; ``ECFP4`` scores Morgan radius-2 fingerprint Tanimoto on the
assembled product. ``onepot`` uses its own method and ignores this input."""

LIGAND_SEARCH_DEFAULT_FINGERPRINT = "MCS"
"""Similarity method used when the caller does not choose one."""

LIGAND_SEARCH_LIMIT_MIN = 1
"""Minimum ``limit`` accepted by ligand search."""

LIGAND_SEARCH_LIMIT_MAX = 100_000
"""Maximum ``limit`` accepted by ligand search.

The limit is applied once, after hits from every selected library are merged and
ranked together, so one library can fill it. A search that covers only
:data:`LIGAND_SEARCH_CAPPED_LIBRARIES` is held to
:data:`LIGAND_SEARCH_CAPPED_LIMIT_MAX` instead.

This is the ceiling the tool's input schema accepts, not a promise about how
long such a search takes. A limit in the tens of thousands may take much
longer to run and can outlast
:data:`LIGAND_SEARCH_RUN_TIMEOUT_SECONDS`; submit one asynchronously and wait
for it instead of relying on the default blocking timeout."""

LIGAND_SEARCH_CAPPED_LIBRARIES: frozenset[str] = frozenset({"onepot"})
"""Libraries that cannot fill a ``limit`` above
:data:`LIGAND_SEARCH_CAPPED_LIMIT_MAX`.

A search is held to that lower ceiling only when every library it selects is in
this set; adding any other library lifts it to :data:`LIGAND_SEARCH_LIMIT_MAX`."""

LIGAND_SEARCH_CAPPED_LIMIT_MAX = 1000
"""Maximum ``limit`` for a search that covers only
:data:`LIGAND_SEARCH_CAPPED_LIBRARIES`."""

LIGAND_SEARCH_LARGE_LIMIT_MIN_VERSION = "3.1.0"
"""Oldest ligand-search release that accepts a ``limit`` above
:data:`LIGAND_SEARCH_CAPPED_LIMIT_MAX`.

Older releases cap ``limit`` at :data:`LIGAND_SEARCH_CAPPED_LIMIT_MAX` in their
input schema and refuse anything larger. The SDK cannot gate on this by itself:
its default tool version is a bare major, which the platform resolves to the
newest registered release of that major, so what a given environment accepts
depends on what is registered there. A full version that the caller pins is sent
as given, and the release it names has to be at least this one."""

LIGAND_SEARCH_DEFAULT_LIMIT = 1000
"""Number of hits requested when the caller does not choose a ``limit``."""

LIGAND_SEARCH_RUN_TIMEOUT_SECONDS = 900.0
"""Longest (seconds) a blocking :meth:`LigandSearch.run` waits for the search.

Searches over Enamine REAL run as a queued job rather than returning in the
create call, and typically take a few minutes. When the wait runs out the
search keeps running: call ``wait()`` and then ``get_results()`` on the same
instance."""

LIGAND_SEARCH_POLL_INTERVAL_SECONDS = 5.0
"""Seconds between status checks while a blocking ``run()`` waits."""

LIGAND_SEARCH_RESULT_ROWS_LIMIT = 10
"""Result rows read when looking for a run's results pointer row.

A run publishes exactly one such row, so a handful is enough to find it."""

LIGAND_SEARCH_THRESHOLD_MIN = 0.0
"""Minimum similarity ``threshold`` accepted by ligand search."""

LIGAND_SEARCH_THRESHOLD_MAX = 1.0
"""Maximum similarity ``threshold`` accepted by ligand search."""

LIGAND_SEARCH_DEFAULT_THRESHOLD = 0.4
"""Similarity threshold used when the caller does not choose one."""

LIGAND_SEARCH_RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    "row_id",
    "smiles",
    "inchikey",
    "library",
    "vendor_name",
    "vendor_catalog_id",
    "vendor_url",
    "price_usd",
    "supplier_risk",
    "result_type",
    "reaction_rules",
    "score",
    "score_is_lower_bound",
    "match_size",
    "vendor_molecular_weight",
    "vendor_logp",
    "vendor_tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "heavy_atoms",
)
"""Column order of the ligand search results CSV.

Not every column is populated for every library. ``vendor_catalog_id`` and
``vendor_url`` are blank for every row today: a reconstructed REAL product has
no catalog entry, and Onepot returns neither. ``price_usd`` and ``supplier_risk``
are populated for Onepot rows only."""

IMPORT_DATASET_RESULT_LANE_MIN_VERSION = "4.0.2"
"""Oldest import-dataset version that accepts the ``result_lane`` input.

Older versions reject unknown inputs, so ``result_lane`` is only sent when the
pinned import-dataset version is at least this one."""

POSE_REGISTRATION_RESULT_LANE = "fast"
"""Data-platform result lane requested for pose registration imports."""

CANDIDATE_SELECTION_STRATEGIES: tuple[str, ...] = ("score", "diversity", "coverage")
"""Strategies a candidate batch budget is split between, in the order unfillable
budget is handed on."""

CANDIDATE_DEFAULT_BUDGET_SHARES = MappingProxyType(
    {"score": 0.5, "diversity": 0.3, "coverage": 0.2}
)
"""Default split of a batch budget between the selection strategies (read-only)."""

CANDIDATE_SELECTED_BY_COLUMN = "selected_by"
"""Column recording which strategy selected each row of a candidate batch.

Besides the strategy names, ``fill`` marks a row taken because every strategy ran
dry while budget remained, and ``all`` marks a pool small enough to be taken whole."""

CANDIDATE_STRUCTURE_KEY_COLUMN = "structure_key"
"""Column holding the normalized structure a candidate was deduplicated on.

A frame built from ligand records carries a field of this name holding their
identity on the platform. Deduplicating such a frame recomputes the column and
warns that it did, since a later join on what it held would match nothing."""

CANDIDATE_DUPLICATE_COUNT_COLUMN = "duplicate_count"
"""Column holding how many pool rows a deduplicated candidate stands for.

This is the size of its group, the surviving row included, so a candidate seen
once holds 1 and never 0."""

CANDIDATE_SOURCES_COLUMN = "sources"
"""Column listing every source a deduplicated candidate was seen in."""

CANDIDATE_DEFAULT_SEED = 0xF00D
"""Default seed for the diversity pick. Seeds run from 0 to CANDIDATE_MAX_SEED:
RDKit treats a negative seed as 'random', which would break repeatability."""

CANDIDATE_MORGAN_RADIUS = 2
"""Morgan fingerprint radius used to measure structural diversity."""

CANDIDATE_MORGAN_BITS = 2048
"""Morgan fingerprint length used to measure structural diversity."""

CANDIDATE_MAX_SEED = 2**31 - 1
"""Largest seed the diversity picker accepts. RDKit's MaxMin picker stores its seed
in a signed 32-bit integer: it refuses a larger one outright, raising an
OverflowError from the conversion, and reads a negative one as 'random'."""

CANDIDATE_BUDGET_MAX = 100_000
"""Most candidates one run may keep, register and dock.

A run registers a project ligand for every candidate it keeps and never removes
one, so the budget is an upper bound on what a single run writes into a project.
It is bounded so that a mistyped budget cannot turn into an unbounded
registration before any price is known."""

CANDIDATE_MAX_ATOMS = 500
"""Most atoms a structure may have to be used at all. It is checked wherever a
structure is parsed, so it gates diversity picking and batch selection as well as
normalization. RDKit's canonical SMILES writer recurses once per atom along a
chain, and running out of stack kills the whole process in a way that cannot be
caught. How long a chain it survives depends
on the stack: about 15,000 atoms on an 8 MiB stack, between 1,000 and 1,200 on the
512 KiB that a secondary thread gets on macOS, and fewer than 1,000 on a 512 KiB
stack on Linux. This is sized well inside the small stacks rather than the large
one. No small-molecule candidate comes near it."""

CANDIDATE_MAX_SMILES_CHARS = 10 * CANDIDATE_MAX_ATOMS
"""Longest SMILES text, not counting any extension after the first space, that is
parsed at all. RDKit's parse time grows quadratically with chain length (about 4 s
at 20,000 atoms, over a minute at 80,000), so the atom limit alone, which can only be
checked after parsing, would let one oversized string stall a whole pool. Ten
characters per allowed atom covers the charges, ring digits and branches of an
ordinary spelling. A deliberately verbose one does exceed it: writing every hydrogen
explicitly takes about eleven characters per atom, so such a structure is refused for
its length while still inside the atom cap."""

CANDIDATE_SITE_SEARCH_LABEL = "search"
"""Value of the ``site`` column for a candidate that no enumeration produced.

Enumerated candidates carry the label of the position they were grown from
(``s1``, ``s2``, ...); a candidate that only a library search returned carries
this one, so the coverage share of a batch counts the search hits as one group."""

CANDIDATE_NOTATION_MARKER = " |"
"""Start of a SMILES extension block, such as the one that records enhanced stereo.

A normalized structure that contains it cannot be read by every consumer, and
removing the block would change what the stereo annotation means."""

CANDIDATE_PROPERTY_REASON_PREFIX = "property:"
"""Prefix of the reason recorded for a candidate that fell outside a property window.

The window follows the prefix, for example ``property:molecular_weight <= 500``."""

CANDIDATE_REASON_DUPLICATE = "duplicate"
"""Reason: the row was merged into a surviving row of the same structure."""

CANDIDATE_REASON_UNPARSABLE_STRUCTURE = "unparsable_structure"
"""Reason: the structure is missing, cannot be parsed, is too large or has no carbon atom."""

CANDIDATE_REASON_UNSUPPORTED_NOTATION = "unsupported_notation"
"""Reason: the normalized structure carries a SMILES extension block."""

CANDIDATE_REASON_EXCLUDED_KNOWN = "excluded_known"
"""Reason: the structure is the reference structure or one the caller excluded."""

CANDIDATE_REASON_MISSING_PROPERTY = "missing_property"
"""Reason: a filtered property has no value for the row."""

CANDIDATE_REASON_FIXED_CORE_LOST = "fixed_core_lost"
"""Reason: the structure does not contain the core that had to be kept."""

CANDIDATE_REASON_BELOW_BUDGET = "below_budget"
"""Reason: the row passed every filter but was not chosen within the budget."""

CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED = "dock_preflight_rejected"
"""Reason: the docking tool's input checks reject the ligand."""

CANDIDATE_REASON_REGISTRATION_UNRESOLVED = "registration_unresolved"
"""Reason: no platform ligand could be matched to the candidate."""

CANDIDATE_REASON_NO_POSE = "no_pose"
"""Reason: docking produced no scored pose for the ligand."""

CANDIDATE_REASON_COST_CAP = "cost_cap"
"""Reason: the work was not started because it would exceed the cost cap."""

CANDIDATE_REASON_EXECUTION_FAILED = "execution_failed"
"""Reason: the execution that should have produced the row failed."""

CANDIDATE_REASON_INGESTION_PENDING = "ingestion_pending"
"""Reason: the results of the execution have not been ingested yet."""

CANDIDATE_REASON_UPDATE_FAILED = "update_failed"
"""Reason: updating the platform record of the ligand failed."""

CANDIDATE_REASON_ANNOTATE_SKIPPED_EXISTING = "annotate_skipped_existing"
"""Reason: the ligand is not one the run created (it existed before the run, or a create merged into it), so it was not annotated."""

CANDIDATE_REASONS: tuple[str, ...] = (
    CANDIDATE_REASON_DUPLICATE,
    CANDIDATE_REASON_UNPARSABLE_STRUCTURE,
    CANDIDATE_REASON_UNSUPPORTED_NOTATION,
    CANDIDATE_REASON_EXCLUDED_KNOWN,
    CANDIDATE_REASON_MISSING_PROPERTY,
    CANDIDATE_REASON_FIXED_CORE_LOST,
    CANDIDATE_REASON_BELOW_BUDGET,
    CANDIDATE_REASON_DOCK_PREFLIGHT_REJECTED,
    CANDIDATE_REASON_REGISTRATION_UNRESOLVED,
    CANDIDATE_REASON_NO_POSE,
    CANDIDATE_REASON_COST_CAP,
    CANDIDATE_REASON_EXECUTION_FAILED,
    CANDIDATE_REASON_INGESTION_PENDING,
    CANDIDATE_REASON_UPDATE_FAILED,
    CANDIDATE_REASON_ANNOTATE_SKIPPED_EXISTING,
)
"""Every reason code a candidate stage can record, as a fixed vocabulary.

A property window adds one more family of codes that is not listed because the
window is part of the code: :data:`CANDIDATE_PROPERTY_REASON_PREFIX` followed by
the window. Assembling candidates writes only the first seven codes and that
family; the others belong to the later steps."""

CANDIDATE_STAGES: tuple[str, ...] = (
    "decompose",
    "search",
    "enumerate",
    "assemble",
    "prescreen",
    "register",
    "dock",
    "rank",
    "annotate",
)
"""Stages of a candidate run, in the order they happen, for stage counts."""

DOCKING_SUPPORTED_ELEMENTS: frozenset[str] = frozenset(
    {
        "H",
        "C",
        "N",
        "O",
        "S",
        "P",
        "F",
        "I",
        "Cl",
        "Br",
        "Si",
        "At",
        "Se",
        "Li",
        "Yb",
        "Mg",
        "Ca",
        "Zn",
        "Mo",
        "Mn",
        "Cu",
        "As",
        "Fe",
        "Na",
        "K",
        "Hg",
        "Co",
        "U",
        "Cd",
        "Ni",
    }
)
"""Elements the constrained docking tool accepts in a ligand (30 symbols).

This is a copy of the tool's own list, kept here so that a candidate can be
screened before it is registered and docked. The platform's check is the
authority: the tool's list can change without a release of this package, so a
candidate this copy rejects may be accepted by the tool (the candidate is lost
for nothing) and one it accepts may still be rejected (the docking step then
isolates it). Boron, tin and platinum are not on the list."""

DOCKING_METAL_ELEMENTS: frozenset[str] = frozenset(
    {
        "Li",
        "Yb",
        "Mg",
        "Ca",
        "Zn",
        "Mo",
        "Mn",
        "Cu",
        "As",
        "Fe",
        "Na",
        "K",
        "Hg",
        "Co",
        "U",
        "Cd",
        "Ni",
    }
)
"""The metals of :data:`DOCKING_SUPPORTED_ELEMENTS` (17 symbols).

A ligand whose every heavy atom is one of these is an ion, not a small molecule,
and the docking tool rejects it. Like the list it belongs to, this is a copy of
what the tool uses, and the platform's check is the authority."""

DOCKING_ENTITY_RESOLUTION_CHECK = "input_entity_resolution"
"""Name of the docking tool's check that an input (a ligand, but also the pocket
or the reference pose) can be looked up on the platform.

It counts as specific to one ligand only when its message names a ligand."""

DOCKING_FILE_DOWNLOAD_CHECK = "input_file_download"
"""Name of the docking tool's check that an input's structure file can be read.

Like :data:`DOCKING_ENTITY_RESOLUTION_CHECK` it is made for the protein and the
reference pose as well, so it counts as specific to one ligand only when its
message names a ligand."""

DOCKING_UNSAFE_PATH_CHECK = "unsafe_file_path"
"""Name of the docking tool's check that an input's workspace path is usable.

It is made for every input, so it counts as specific to one ligand only when its
message names a ligand."""

DOCKING_DISCONNECTED_CHECK = "ligand_disconnected"
"""Name of the docking tool's check that a ligand is one connected fragment.

The tool skips a disconnected ligand when the request holds more than one
ligand, and rejects the request when it holds that ligand alone. So the check is
only ever reported for a request of one ligand, where its message names that
ligand."""

DOCKING_SHARED_INPUT_CHECKS: frozenset[str] = frozenset(
    {
        "ligand_pdbqt_unsupported_elements",
        "ligand_pdbqt_metal_only",
        "constrained_ligand_structure_3d",
    }
)
"""Names of per-ligand checks that the docking tool also makes for the reference pose.

The problem does not say which input it is about, and unlike the three checks
that name a ligand in their message, these say the same for a ligand as for the
pose. A rejection by one of them is therefore isolated like any other
per-ligand rejection, but a stop that reports it says the reference pose may be
the cause."""

DOCKING_PER_LIGAND_CHECKS: frozenset[str] = frozenset(
    {
        "ligand_smiles_parseable",
        "ligand_pdbqt_unsupported_elements",
        "ligand_pdbqt_metal_only",
        "ligand_smiles_kekulize",
        "ligand_smiles_embed",
        "ligand_input_required",
        "constrained_ligand_structure_3d",
        DOCKING_DISCONNECTED_CHECK,
        DOCKING_ENTITY_RESOLUTION_CHECK,
        DOCKING_FILE_DOWNLOAD_CHECK,
        DOCKING_UNSAFE_PATH_CHECK,
    }
)
"""Names of the docking tool's input checks that can fail for one ligand.

A docking request that fails any of these when it is created is rejected as a
whole, before it is quoted, so nothing is spent. A rejection whose checks are
all in this set can be isolated by splitting the request. A check that is not in
it says that the request itself is wrong, and splitting it would not help; so
does one of the three that are made for the other inputs too
(:data:`DOCKING_ENTITY_RESOLUTION_CHECK`, :data:`DOCKING_FILE_DOWNLOAD_CHECK`
and :data:`DOCKING_UNSAFE_PATH_CHECK`) when its message does not name a ligand.
Three more are made for the reference pose too, but their message is the same
for the pose as for a ligand (:data:`DOCKING_SHARED_INPUT_CHECKS`), so they stay
here and a stop that reports them names the pose as a possible cause.

This is a copy of the tool's rules: a check the tool adds is unknown here until
this package is released again, and a request rejected for it stops the call
instead of setting one ligand aside."""

DOCKING_UNREADABLE_STRUCTURE_CHECK = "ligand_structure_unreadable"
"""Name this package gives a structure its own ligand class cannot read.

It is not one of the docking tool's checks. The tool reads a structure with a
looser pipeline than :class:`~deeporigin.drug_discovery.structures.ligand.Ligand`
does, so a structure can pass the local screen and the tool's own checks and
still not be loadable here, in which case no request can carry it. A candidate
of that kind is reported under this name instead of stopping the call."""

DOCKING_TRANSIENT_CHECKS: frozenset[str] = frozenset(
    {
        DOCKING_ENTITY_RESOLUTION_CHECK,
        DOCKING_FILE_DOWNLOAD_CHECK,
    }
)
"""The per-ligand checks whose cause can be gone by the next call.

Both read something from the platform rather than from the molecule, so the
same request can be accepted later. A stored rejection whose problems are all
of these is not replayed: the request is made again, which costs nothing if it
is rejected again. Every other check reads the molecule and gives the same
answer every time, so its rejection is replayed instead of being sent again."""

DOCKING_REJECTED_TOLERATED = 2
"""Ligands per round that the tool's input checks may reject without stopping it.

The share of a round that may be rejected only means something for a round of
some size: one rejected ligand is more than 5 percent of any round below twenty.
Up to this many are accepted whatever the share, unless the share allowed is zero."""

_TEXT_DTYPE = "object"
_FLOAT_DTYPE = "float64"
_NULLABLE_INT_DTYPE = "Int64"
_BOOL_DTYPE = "boolean"

# The structure column and the descriptor columns of the table carry the names
# the tool results give them. They are spelled here rather than taken from the
# result tuples by position: a name or an order that changes on the tool side
# is then a failing test that names both spellings, not a module that cannot be
# imported. A test checks that the two agree.

CANDIDATE_TABLE_DTYPES = MappingProxyType(
    {
        "candidate_id": _TEXT_DTYPE,
        "smiles": _TEXT_DTYPE,
        CANDIDATE_STRUCTURE_KEY_COLUMN: _TEXT_DTYPE,
        "source": _TEXT_DTYPE,
        CANDIDATE_SOURCES_COLUMN: _TEXT_DTYPE,
        CANDIDATE_DUPLICATE_COUNT_COLUMN: "int64",
        "origin": _TEXT_DTYPE,
        "library": _TEXT_DTYPE,
        "search_mode": _TEXT_DTYPE,
        "site": _TEXT_DTYPE,
        "parent_smiles": _TEXT_DTYPE,
        "parent_ligand_id": _TEXT_DTYPE,
        "source_row_id": _NULLABLE_INT_DTYPE,
        "replace_ix": _TEXT_DTYPE,
        "similarity": _FLOAT_DTYPE,
        "source_score": _FLOAT_DTYPE,
        "score_is_lower_bound": _BOOL_DTYPE,
        "molecular_weight": _FLOAT_DTYPE,
        "logp": _FLOAT_DTYPE,
        "tpsa": _FLOAT_DTYPE,
        "hbond_donor_count": _FLOAT_DTYPE,
        "hbond_acceptor_count": _FLOAT_DTYPE,
        "rotatable_bond_count": _FLOAT_DTYPE,
        "heavy_atoms": _NULLABLE_INT_DTYPE,
        CANDIDATE_SELECTED_BY_COLUMN: _TEXT_DTYPE,
        "dock_order": "int64",
    }
)
"""Columns of a candidate table that assembling fills, with their pandas dtypes (read-only).

The order is the column order of the table. ``object`` columns hold text, and
what a source wrote in one is written as text (a missing value stays missing,
as ``None`` or NaN); the one exception is ``sources``, which holds a list of
source labels per row. ``float64`` columns use NaN for a missing value, and
``Int64`` and ``boolean`` are the nullable pandas types (a missing value is
``<NA>``). The six descriptor columns are floats, counts among them, so that a
value can be missing until it is computed; ``heavy_atoms``, which assembling
always fills, is a nullable integer. Columns added by later steps (platform
ids, docking results, ranks) are not listed."""

CANDIDATE_DOCK_STATUS_COLUMN = "dock_status"
"""Column of the candidate table that says how docking ended for the candidate."""

CANDIDATE_DOCK_REASON_COLUMN = "dock_reason"
"""Column that holds the reason code of a candidate that was not scored."""

CANDIDATE_POSE_SCORE_COLUMN = "pose_score"
"""Column that holds the best pose score of a docked candidate (higher is better)."""

CANDIDATE_BINDING_ENERGY_COLUMN = "binding_energy"
"""Column that holds the binding energy of the chosen pose (lower is better)."""

CANDIDATE_POSE_ID_COLUMN = "pose_id"
"""Column that holds the result id of the chosen pose."""

CANDIDATE_DOCK_CONSTRAINED_COLUMN = "dock_constrained"
"""Column that says whether the chosen pose was docked with the constraint.

``False`` means the tool docked the ligand without it; a missing value means the
pose row did not say."""

CANDIDATE_DOCK_EXECUTION_COLUMN = "dock_execution_id"
"""Column that holds the execution that produced the chosen pose."""

CANDIDATE_DOCK_TOOL_VERSION_COLUMN = "dock_tool_version"
"""Column that holds the tool version recorded on the chosen pose."""

CANDIDATE_DOCK_ROUND_COLUMN = "dock_round"
"""Column that holds the round of the execution that produced the chosen pose.

0 is the first pass; later rounds dock again the ligands that had no pose."""

CANDIDATE_DOCK_STATUS_SCORED = "scored"
"""Docking status: the candidate has a pose score."""

CANDIDATE_DOCK_STATUS_FAILED = "failed"
"""Docking status: the candidate was docked and no pose came back."""

CANDIDATE_DOCK_STATUS_SKIPPED = "skipped"
"""Docking status: the candidate was deliberately not docked.

Either the spending cap left no room for its shard, or it has no ligand id of
its own, so there was nothing to dock. ``dock_reason`` says which.
"""

CANDIDATE_DOCK_STATUS_PENDING = "pending"
"""Docking status: the candidate has no result yet, or its result is not readable yet."""

CANDIDATE_DOCK_TABLE_DTYPES = MappingProxyType(
    {
        CANDIDATE_DOCK_STATUS_COLUMN: _TEXT_DTYPE,
        CANDIDATE_DOCK_REASON_COLUMN: _TEXT_DTYPE,
        CANDIDATE_POSE_SCORE_COLUMN: _FLOAT_DTYPE,
        CANDIDATE_BINDING_ENERGY_COLUMN: _FLOAT_DTYPE,
        CANDIDATE_POSE_ID_COLUMN: _TEXT_DTYPE,
        CANDIDATE_DOCK_CONSTRAINED_COLUMN: _BOOL_DTYPE,
        CANDIDATE_DOCK_EXECUTION_COLUMN: _TEXT_DTYPE,
        CANDIDATE_DOCK_TOOL_VERSION_COLUMN: _TEXT_DTYPE,
        CANDIDATE_DOCK_ROUND_COLUMN: _NULLABLE_INT_DTYPE,
    }
)
"""Columns that docking adds to a candidate table, with their pandas dtypes (read-only).

The order is the column order: docking appends these columns to the table in
the order they are written here, so moving one moves the column. ``object``
columns hold text (``dock_status``, ``dock_reason``, ``pose_id``,
``dock_execution_id`` and ``dock_tool_version``), with ``None`` for a missing
value. ``float64`` columns use NaN for a missing value; ``boolean`` and
``Int64`` are the nullable pandas types, whose missing value is ``<NA>``."""

CANDIDATE_REGISTRATION_CREATED = "created"
"""Registration of a candidate: the run made the platform ligand, so it owns it."""

CANDIDATE_REGISTRATION_EXISTING = "existing"
"""Registration of a candidate: the ligand existed before the run (or was merged into)."""

CANDIDATE_REGISTRATION_UNRESOLVED = "unresolved"
"""Registration of a candidate: no platform ligand could be matched to it."""

LIGAND_TAG_RUN_NAME = "cw_run_name"
"""Ligand tag key that holds the run's name for the ligand.

Writing it is part of annotating a ligand the run owns, so a ligand that carries
it is in the final batch of the run whose session it also carries. A later call
of the same run that ends with another final batch takes it off the ligands that
left; the parent tag stays, and registration reads either of them to tell a
ligand the run annotated from one an earlier write of the same run merely
touched.
"""

LIGAND_TAG_PARENT = "cw_parent"
"""Ligand tag key that holds the identifier of the ligand or structure a candidate was derived from.

It is written when the ligand is annotated and is kept when the annotation is
taken back, so it also marks a ligand the run owns.
"""

LIGAND_TAG_RANK = "cw_rank"
"""Ligand tag key that holds the rank a candidate reached in the run.

Only the ligands of the current final batch carry it: a later call of the same
run takes it off the ligands that left the batch.
"""

LIGAND_REGISTRATION_MAX_CHUNK_SIZE = 1000
"""Largest number of ligands one registration request may carry."""

LIGAND_REGISTRATION_FIRST_CHUNK_ROWS = 1
"""Rows in each create request of the careful start of a registration.

A look-up that cannot see the project's ligands cannot be told from an empty
project, so a create is the first chance to see a merge. Every request of the
careful start carries this many rows, so one such request puts at most this
many ligands at risk; how many requests the careful start may make before it
stops is ``LIGAND_REGISTRATION_PROBE_ROWS``.
"""

LIGAND_REGISTRATION_PROBE_ROWS = 3
"""Single-row create requests that may leave no ligand before a registration stops.

A row whose create produced no ligand the look-up can find says nothing: the
database may have skipped its structure, or the look-up may be blind to the
project's ligands. The registration sends the next row on its own as well, and
stops once this many rows in a row have left it none the wiser.
"""

LIGAND_REGISTRATION_UNRESOLVED_TOLERATED = 2
"""Candidates that may stay unresolved without the share limit stopping the call.

A limit of ``0`` allows none.
"""

LIGAND_LOOKUP_BATCH_SIZE = 500
"""Number of structures looked up per search request when finding ligands."""

LIGAND_LOOKUP_KEY_MAX_CHARS = 1000
"""Longest structure text the platform's canonical look-up accepts.

The platform refuses a longer one for the whole request, so a structure above it
is not looked up on its canonical form and is not sent for registration.
"""

LIGAND_NAME_MAX_CHARS = 256
"""Longest name the platform accepts for a ligand.

The platform refuses an update that sets a longer name, for the whole request.
"""

LIGAND_REGISTRATION_MAX_SPLIT_DEPTH = 3
"""How many times a timed-out registration request is split in two before giving up."""

RUN_ID_PATTERN = r"^[A-Za-z0-9]{8}[A-Za-z0-9-]{0,56}\Z"
"""Format of a run id: 8 to 64 characters, the first 8 letters or digits.

A run id is the session of the client that runs a candidate workflow, so every
platform step of the run can be found again from it. The first 8 characters are
part of every execution name, which is why they must not contain a separator,
and why two run ids of one project must differ within them. A pasted
``str(uuid.uuid4())`` matches. The pattern ends with ``\\Z`` and not ``$`` so
that a trailing newline is refused however it is matched."""

EXECUTION_NAME_PREFIX = "cw"
"""Prefix of the name of every execution a candidate run creates.

Names read ``<prefix>:<run8>:<step>:<index>:<hash>``, so the executions of a run
can be told from any other execution of the project."""

DOCKING_COST_TOLERANCE = 1e-9
"""Amounts of docking cost closer than this are equal.

Rounding noise in a sum of prices (twelve prices of 0.2 add up to
2.4000000000000004) must not decide whether a cost is above a cap."""
