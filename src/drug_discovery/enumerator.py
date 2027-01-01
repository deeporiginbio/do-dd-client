"""Enumerator -- generate analogue libraries from a parent ligand (served, sync-only).

Backed by the served platform tool ``deeporigin.enumerator`` (a ``direct``
execution). One :class:`Enumerator` is configured with a single ``job_type`` and
executed with a blocking :meth:`run`, which returns a :class:`pandas.DataFrame`.

The tool exposes four ``job_type`` values:

- ``SCAFFOLD`` -- CReM matched-molecular-pair (MMP) enumeration that grows a
  fragment at a single attachment atom (one ``replace_ix`` index).
- ``ANALOGUE`` -- CReM MMP enumeration that swaps a connected fragment (one or
  more ``replace_ix`` indices forming a connected substructure).
- ``AVAILABLE_REACTIONS`` -- discovers named-reaction sites on the parent and
  returns their atom indices. Writes no CSV; the DataFrame is built from the
  inline result list.
- ``REACTION`` -- enumerates products against the Enamine fragment library at
  explicit ``reaction_sites``. Each site must match a hit returned by a prior
  ``AVAILABLE_REACTIONS`` run.

``SCAFFOLD`` and ``ANALOGUE`` are the two MMP flavors.

Usage::

    from deeporigin.drug_discovery import Enumerator, Ligand

    parent = Ligand.from_smiles("Brc1ccccc1")

    # MMP: grow a fragment at atom 0
    df = Enumerator(ligand=parent, job_type="SCAFFOLD", replace_ix=0).run()

    # Discover reaction sites, then enumerate against them
    sites = Enumerator(ligand=parent, job_type="AVAILABLE_REACTIONS").run()
    df = Enumerator(
        ligand=parent,
        job_type="REACTION",
        reaction_sites=[
            {"reaction_id": "suzuki", "reactant_role": "core_halide", "atom_indices": [0, 1]},
        ],
    ).run()
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Self

from beartype import beartype
import pandas as pd

from deeporigin.drug_discovery.execution import Execution
from deeporigin.drug_discovery.execution_mixins import SyncExecutableMixin
from deeporigin.drug_discovery.structures.ligand import Ligand
from deeporigin.exceptions import DeepOriginException, PlatformRestrictionError
from deeporigin.platform.client import DeepOriginClient
from deeporigin.platform.constants import TOOL_KEYS_AND_VERSIONS, is_success_status
from deeporigin.utils.constants import (
    ENUMERATOR_AVAILABLE_REACTIONS_COLUMNS,
    ENUMERATOR_JOB_TYPES,
    ENUMERATOR_MAX_FRAGMENT_SIZE_MAX,
    ENUMERATOR_MAX_FRAGMENT_SIZE_MIN,
    ENUMERATOR_MAX_REACTION_SITES,
    ENUMERATOR_MMP_JOB_TYPES,
    ENUMERATOR_RADIUS_MAX,
    ENUMERATOR_RADIUS_MIN,
    ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION,
    ENUMERATOR_SEED_MAX,
    ENUMERATOR_SEED_MIN,
    ENUMERATOR_TARGET_COUNT_MAX,
    ENUMERATOR_TARGET_COUNT_MIN,
)

_DEFAULT_MAX_FRAGMENT_SIZE = 10
_AVAILABLE_REACTIONS = "AVAILABLE_REACTIONS"
_TARGET_COUNT = "target_count"
_SEED = "seed"
_SAMPLING_RANGES: dict[str, tuple[int, int]] = {
    _TARGET_COUNT: (ENUMERATOR_TARGET_COUNT_MIN, ENUMERATOR_TARGET_COUNT_MAX),
    _SEED: (ENUMERATOR_SEED_MIN, ENUMERATOR_SEED_MAX),
}
"""Accepted ``(minimum, maximum)`` of each sampling input, keyed by input name."""


def _normalize_replace_ix(replace_ix: int | list[int] | None) -> list[int] | None:
    """Normalize ``replace_ix`` to a list of atom indices (or ``None``).

    Args:
        replace_ix: A single atom index, a list of atom indices, or ``None``.

    Returns:
        A list of atom indices, or ``None`` when ``replace_ix`` is ``None``.
    """
    if replace_ix is None:
        return None
    if isinstance(replace_ix, int):
        return [replace_ix]
    return list(replace_ix)


def _restore_sampling_input(name: str, value: Any, execution_id: Any) -> int | None:
    """Return a stored sampling input as a validated ``int``, keeping ``None`` as ``None``.

    The constructor refuses a ``bool``, a non-integer and a value outside the
    input's range; a stored record is held to the same rules, so a value the SDK
    would not accept cannot return through rehydration and be sent again
    verbatim. A value recorded as a string of digits is read as the number it
    spells. The job-type rules are not applied here: a record may carry an input
    the platform resolved for a mode that ignores it, and refusing to rehydrate
    such an execution would help no one.

    Args:
        name: Tool input name (``target_count`` or ``seed``), used in messages.
        value: The stored value, or ``None`` when the input was not recorded.
        execution_id: Id of the execution being rehydrated, named in messages.

    Returns:
        The integer value, or ``None`` when ``value`` is ``None``.

    Raises:
        ValueError: If the stored value is not an integer, is a ``bool``, or lies
            outside the range the input accepts.
    """
    if value is None:
        return None
    restored: Any = value
    if isinstance(restored, str):
        try:
            restored = int(restored)
        except ValueError:
            restored = None
    if isinstance(restored, bool) or not isinstance(restored, int):
        raise ValueError(
            f"Cannot rehydrate Enumerator: stored {name} {value!r} is not an "
            f"integer (execution id {execution_id!r})."
        )
    minimum, maximum = _SAMPLING_RANGES[name]
    if not (minimum <= restored <= maximum):
        raise ValueError(
            f"Cannot rehydrate Enumerator: stored {name} {value!r} is outside "
            f"the accepted range {minimum} to {maximum} "
            f"(execution id {execution_id!r})."
        )
    return restored


def _check_int_range(name: str, value: int, *, minimum: int, maximum: int) -> None:
    """Refuse an integer input that is a ``bool`` or outside a range.

    ``bool`` is a subclass of ``int``, so a type check alone lets ``True``
    through; it is refused here explicitly.

    Args:
        name: Argument name, used in the error message.
        value: The value to check.
        minimum: Smallest accepted value (inclusive).
        maximum: Largest accepted value (inclusive).

    Raises:
        ValueError: If ``value`` is a ``bool`` or lies outside ``[minimum, maximum]``.
    """
    if isinstance(value, bool) or not (minimum <= value <= maximum):
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}, got {value!r}."
        )


class Enumerator(Execution, SyncExecutableMixin):
    """Enumerate analogues of a parent ligand via the served enumerator tool.

    Configure the instance with a parent :class:`~deeporigin.drug_discovery.structures.ligand.Ligand`,
    a ``job_type``, and its mode-specific parameters, then call :meth:`run` to
    execute synchronously and receive a :class:`pandas.DataFrame`.

    For ``SCAFFOLD`` / ``ANALOGUE`` / ``REACTION`` the DataFrame is parsed from
    the tool's descriptor-enriched ``results.csv``. For ``AVAILABLE_REACTIONS``
    the DataFrame is built from the inline ``available_reactions`` list (no CSV
    is written).

    Attributes:
        ligand: Parent ligand whose ``smiles`` (and optional ``id``) is enumerated.
        job_type: One of ``SCAFFOLD``, ``ANALOGUE``, ``AVAILABLE_REACTIONS``, ``REACTION``.
        replace_ix: RDKit atom indices marking the MMP enumeration site (MMP modes).
        reaction_sites: Named-reaction sites for REACTION enumeration.
        radius: CReM environment radius (MMP modes).
        max_fragment_size: Maximum heavy atoms in the added/replacement fragment (MMP modes).
        target_count: Number of products to return, or ``None`` to use the
            tool's own default limit. A run returns that many whenever the tool
            finds that many distinct products; a shorter result means it ran out.
        seed: Sampling seed that makes the retained subset repeatable, or ``None``
            to let the tool choose one per execution.
        cap_hit: Whether the last run found more products than it returned and
            dropped the surplus (MMP/REACTION), or ``None`` before a run or for
            ``AVAILABLE_REACTIONS``.
    """

    tool_key: str = TOOL_KEYS_AND_VERSIONS["enumerator"]["tool_key"]

    @beartype
    def __init__(
        self,
        *,
        ligand: Ligand,
        job_type: str,
        replace_ix: int | list[int] | None = None,
        reaction_sites: list[dict[str, Any]] | None = None,
        radius: int = ENUMERATOR_RADIUS_MIN,
        max_fragment_size: int = _DEFAULT_MAX_FRAGMENT_SIZE,
        target_count: int | None = None,
        seed: int | None = None,
        tool_version: str = TOOL_KEYS_AND_VERSIONS["enumerator"]["tool_version"],
        client: DeepOriginClient | None = None,
    ) -> None:
        """Configure an enumerator run for a single parent ligand.

        Args:
            ligand: Parent ligand. Its ``smiles`` is sent inline; its ``id`` (when
                set) is echoed back as ``parent_ligand_id`` in the results.
            job_type: Enumeration mode; one of :data:`~deeporigin.utils.constants.ENUMERATOR_JOB_TYPES`.
            replace_ix: RDKit atom index (or indices) marking the enumeration site.
                Required for ``SCAFFOLD`` (exactly one) and ``ANALOGUE`` (one or more,
                forming a connected substructure). Not used for the reaction modes.
            reaction_sites: List of ``{reaction_id, reactant_role, atom_indices}``
                dicts. Required for ``REACTION``; take these verbatim from an
                ``AVAILABLE_REACTIONS`` run. Not used for the MMP modes.
            radius: CReM environment radius for MMP modes (1-5). Defaults to 1.
            max_fragment_size: Maximum heavy atoms in the added/replacement fragment
                for MMP modes (1-15). Defaults to 10.
            target_count: Number of products to return (1-10,000). A run returns
                that many whenever the tool finds that many distinct products;
                a shorter result means it ran out of distinct products within its
                search, which says nothing about other parents or settings. When
                more products are available than are returned, the surplus is
                dropped and the retained subset is an arbitrary sample. Not sent
                when ``None``, in which case the tool applies its own default
                limit. Not used by ``AVAILABLE_REACTIONS``.
            seed: Seed (0-4,294,967,295) for the sampling that picks the retained
                products, so the same inputs, seed, tool version and fragment
                library return the same set. It changes nothing in a ``REACTION``
                run where only one site contributed products. For ``SCAFFOLD``
                and ``ANALOGUE`` a run that came back short is not promised to
                be the same for every seed, because the seed also governs which
                candidates the tool draws. Not sent when ``None``, in which case
                the tool chooses a seed per execution. Not used by
                ``AVAILABLE_REACTIONS``.
            tool_version: Platform tool version to run. Settable so callers can pin
                or upgrade independently of the SDK release.
            client: Optional API client. Uses the default if not provided.

        Raises:
            ValueError: If ``job_type`` is unknown, required mode inputs are missing
                or malformed, numeric bounds are exceeded, a ``bool`` is passed for
                ``target_count`` or ``seed``, or either is set for
                ``AVAILABLE_REACTIONS``.
            beartype.roar.BeartypeCallHintParamViolation: If an argument has the
                wrong type, for example a float or a string for ``target_count``.
        """
        super().__init__(client=client)
        self.tool_version = tool_version
        self._ligand = ligand
        self._job_type = job_type
        self._replace_ix = _normalize_replace_ix(replace_ix)
        self._reaction_sites = reaction_sites
        self._radius = radius
        self._max_fragment_size = max_fragment_size
        self._target_count = target_count
        self._seed = seed
        self._cap_hit: bool | None = None
        self._validate()

    def _validate(self) -> None:
        """Validate the configured inputs for the selected ``job_type``.

        Raises:
            ValueError: If any input is invalid for the selected mode.
        """
        if self._job_type not in ENUMERATOR_JOB_TYPES:
            raise ValueError(
                f"Unknown job_type {self._job_type!r}. "
                f"Allowed: {sorted(ENUMERATOR_JOB_TYPES)}"
            )
        if not self._ligand.smiles:
            raise ValueError("Enumerator requires a ligand with a SMILES string.")
        self._validate_sampling()

        if self._job_type in ENUMERATOR_MMP_JOB_TYPES:
            self._validate_mmp()
        elif self._job_type == "REACTION":
            self._validate_reaction()
        else:  # AVAILABLE_REACTIONS
            if self._replace_ix is not None or self._reaction_sites is not None:
                raise ValueError(
                    "AVAILABLE_REACTIONS takes only a ligand; "
                    "replace_ix and reaction_sites are not allowed."
                )

    def _sampling_inputs(self) -> dict[str, int]:
        """Return the sampling inputs that are set, keyed by tool input name.

        Returns:
            A mapping holding ``target_count`` and ``seed`` when they are not
            ``None``; empty when neither is set.
        """
        candidates = {_TARGET_COUNT: self._target_count, _SEED: self._seed}
        return {name: value for name, value in candidates.items() if value is not None}

    def _validate_sampling(self) -> None:
        """Validate ``target_count`` and ``seed`` for the selected ``job_type``.

        Raises:
            ValueError: If either is set for ``AVAILABLE_REACTIONS``, is a ``bool``,
                or is outside its accepted range.
        """
        requested = self._sampling_inputs()
        if self._job_type == _AVAILABLE_REACTIONS:
            if requested:
                raise ValueError(
                    f"{next(iter(requested))} is not used by {_AVAILABLE_REACTIONS}."
                )
            return
        for name, value in requested.items():
            minimum, maximum = _SAMPLING_RANGES[name]
            _check_int_range(name, value, minimum=minimum, maximum=maximum)

    def _validate_mmp(self) -> None:
        """Validate ``replace_ix`` and numeric bounds for MMP modes (SCAFFOLD / ANALOGUE).

        ``radius`` and ``max_fragment_size`` only affect the MMP payload, so their
        bounds are enforced here rather than for every ``job_type``.
        """
        if not (ENUMERATOR_RADIUS_MIN <= self._radius <= ENUMERATOR_RADIUS_MAX):
            raise ValueError(
                f"radius must be between {ENUMERATOR_RADIUS_MIN} and "
                f"{ENUMERATOR_RADIUS_MAX}, got {self._radius}."
            )
        if not (
            ENUMERATOR_MAX_FRAGMENT_SIZE_MIN
            <= self._max_fragment_size
            <= ENUMERATOR_MAX_FRAGMENT_SIZE_MAX
        ):
            raise ValueError(
                f"max_fragment_size must be between {ENUMERATOR_MAX_FRAGMENT_SIZE_MIN} "
                f"and {ENUMERATOR_MAX_FRAGMENT_SIZE_MAX}, got {self._max_fragment_size}."
            )
        if self._reaction_sites is not None:
            raise ValueError(
                f"reaction_sites is not allowed for job_type {self._job_type!r}."
            )
        if not self._replace_ix:
            raise ValueError(
                f"job_type {self._job_type!r} requires replace_ix (atom indices)."
            )
        if any(ix < 0 for ix in self._replace_ix):
            raise ValueError("replace_ix values must be non-negative atom indices.")
        if self._job_type == "SCAFFOLD" and len(self._replace_ix) != 1:
            raise ValueError(
                "SCAFFOLD requires exactly one replace_ix (the attachment atom)."
            )

    def _validate_reaction(self) -> None:
        """Validate ``reaction_sites`` for the REACTION mode."""
        if self._replace_ix is not None:
            raise ValueError("replace_ix is not allowed for job_type 'REACTION'.")
        if not self._reaction_sites:
            raise ValueError("REACTION requires a non-empty reaction_sites list.")
        if len(self._reaction_sites) > ENUMERATOR_MAX_REACTION_SITES:
            raise ValueError(
                f"reaction_sites accepts at most {ENUMERATOR_MAX_REACTION_SITES} "
                f"entries, got {len(self._reaction_sites)}."
            )
        for site in self._reaction_sites:
            reaction_id = site.get("reaction_id")
            reactant_role = site.get("reactant_role")
            atom_indices = site.get("atom_indices")
            if not isinstance(reaction_id, str) or not reaction_id:
                raise ValueError("Each reaction site needs a non-empty reaction_id.")
            if not isinstance(reactant_role, str) or not reactant_role:
                raise ValueError("Each reaction site needs a non-empty reactant_role.")
            if (
                not isinstance(atom_indices, list)
                or not atom_indices
                or not all(isinstance(i, int) for i in atom_indices)
            ):
                raise ValueError(
                    "Each reaction site needs a non-empty atom_indices list of ints."
                )

    @property
    def ligand(self) -> Ligand:
        """Parent ligand targeted by this enumeration (read-only)."""
        return self._ligand

    @property
    def job_type(self) -> str:
        """Enumeration mode for this run (read-only)."""
        return self._job_type

    @property
    def replace_ix(self) -> list[int] | None:
        """RDKit atom indices marking the MMP enumeration site, if any (read-only)."""
        return list(self._replace_ix) if self._replace_ix is not None else None

    @property
    def reaction_sites(self) -> list[dict[str, Any]] | None:
        """Named-reaction sites for REACTION enumeration, if any (read-only)."""
        return self._reaction_sites

    @property
    def radius(self) -> int:
        """CReM environment radius used for MMP modes (read-only)."""
        return self._radius

    @property
    def max_fragment_size(self) -> int:
        """Maximum heavy atoms in the added/replacement fragment (MMP modes, read-only)."""
        return self._max_fragment_size

    @property
    def target_count(self) -> int | None:
        """Number of products asked for, or ``None`` when not set (read-only).

        A run returns that many whenever the tool finds that many distinct
        products; a shorter result means it ran out of them.
        """
        return self._target_count

    @property
    def seed(self) -> int | None:
        """Sampling seed for the retained products, or ``None`` when not set (read-only)."""
        return self._seed

    @property
    def cap_hit(self) -> bool | None:
        """Whether the last MMP/REACTION run dropped products it had found.

        ``True`` when the tool found more products than ``target_count`` and
        dropped the surplus, so the products returned are an arbitrary sample.
        ``False`` when it returned everything it found, which includes an exact
        fit and a shorter result that ran out of products, so ``False`` does not
        mean the parent was enumerated exhaustively. ``None`` before
        :meth:`run`, or for ``AVAILABLE_REACTIONS`` (which returns every site it
        finds).
        """
        return self._cap_hit

    def __repr__(self) -> str:
        """Return a concise summary of this Enumerator."""
        parts = [f"Enumerator job_type={self._job_type!r}"]
        if self._ligand.id is not None:
            parts.append(f"ligand_id={self._ligand.id!r}")
        if self.id:
            parts.append(f"id={self.id!r}")
        status = getattr(self, "status", None)
        if status:
            parts.append(f"status={status!r}")
        return f"<{' '.join(parts)}>"

    def _make_payload(
        self,
        *,
        approve_amount: int | None = None,
        sync: bool = True,
    ) -> dict[str, Any]:
        """Build the POST body for ``executions.create``.

        The enumerator input schema forbids unknown properties, so ``sync`` is
        sent as a top-level body field (like molprops / system-prep) rather than
        inside ``inputs``. ``target_count`` and ``seed`` are added to ``inputs``
        only when set, so a default call is unchanged and still works against a
        tool version that does not accept them. ``name`` is a top-level field,
        sent only when set.

        Args:
            approve_amount: Spend cap forwarded as ``approveAmount`` when set.
            sync: ``True`` for blocking (direct) execution.

        Returns:
            Payload dict for ``executions.create``.
        """
        ligand_input: dict[str, Any] = {"smiles": self._ligand.smiles}
        if self._ligand.id is not None:
            ligand_input["id"] = self._ligand.id

        inputs: dict[str, Any] = {
            "ligand": ligand_input,
            "job_type": self._job_type,
        }
        if self._job_type in ENUMERATOR_MMP_JOB_TYPES:
            inputs["replace_ix"] = list(self._replace_ix or [])
            inputs["radius"] = self._radius
            inputs["max_fragment_size"] = self._max_fragment_size
        elif self._job_type == "REACTION":
            inputs["reaction_sites"] = [
                {
                    "reaction_id": site["reaction_id"],
                    "reactant_role": site["reactant_role"],
                    "atom_indices": list(site["atom_indices"]),
                }
                for site in (self._reaction_sites or [])
            ]
        if self._job_type != _AVAILABLE_REACTIONS:
            inputs.update(self._sampling_inputs())

        payload: dict[str, Any] = {
            "inputs": inputs,
            "outputs": {},
            "metadata": {},
            "sync": sync,
        }
        if self.name is not None:
            payload["name"] = self.name
        if approve_amount is not None:
            payload["approveAmount"] = approve_amount
        return payload

    def _submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create the execution, explaining a rejection the tool version can cause.

        The default tool version is a bare major, which the platform resolves to
        the newest registered release of that major. ``target_count`` and
        ``seed`` are therefore accepted by the SDK but refused by an environment
        where only an older release is registered, with a message that names no
        version. A caller that pinned a full version is told that the release it
        names has to be that new, because nothing resolves it to a newer one. A
        request the platform refuses is refused with a status of 400
        for other reasons as well, and its message does not always say which
        input it is about, so the explanation is given as what to do if the
        message is about those inputs, and the platform's own words come first.

        Args:
            payload: Body for ``executions.create``.

        Returns:
            The created execution payload.

        Raises:
            PlatformRestrictionError: If the platform refuses the request under
                its licensing or billing rules.
            DeepOriginException: Whatever the create raised, with the
                prerequisite spelled out when the request carried ``target_count``
                or ``seed`` and was refused as a bad request.
        """
        try:
            return self._create_execution(data=payload)
        except PlatformRestrictionError:
            raise
        except DeepOriginException as error:
            sampling = self._sampling_inputs()
            if error.http_status != 400 or not sampling:
                raise
            asked = " and ".join(f"{name}={value}" for name, value in sampling.items())
            if "." in self.tool_version:
                version_note = (
                    f"tool_version={self.tool_version!r} was pinned by the "
                    "caller, so the release it names has to be that new."
                )
                newer = (
                    f"pin enumerator {ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION} or newer"
                )
            else:
                version_note = (
                    f"tool_version={self.tool_version!r} resolves to the newest "
                    "registered release of that major version, so an "
                    "environment still on an older one refuses them."
                )
                newer = "ask for the newer tool version to be registered"
            raise DeepOriginException(
                title="Enumerator rejected the request",
                message=(
                    f"{error.user_message} This enumeration sets {asked}, and "
                    f"those inputs need enumerator "
                    f"{ENUMERATOR_SAMPLING_INPUTS_MIN_VERSION} or newer to be "
                    f"registered. {version_note}"
                ),
                fix=(
                    "If the message above is about target_count or seed, leave "
                    f"them out, or {newer}. If it is about something else, "
                    "correct that input first."
                ),
                http_status=error.http_status,
                response_data=error.response_data,
            ) from error

    @beartype
    def run(self, *, approve_amount: int | None = None) -> pd.DataFrame:
        """Execute the enumeration synchronously (blocking) and return a DataFrame.

        Submits one synchronous execution (``sync=True``), applies the response
        via :meth:`~deeporigin.drug_discovery.execution.Execution.update_from_dto`,
        and returns results via :meth:`get_results`.

        Args:
            approve_amount: Spend cap sent as ``approveAmount``. With ``0`` the
                platform confirms the run only when it is free: one that would
                cost anything is parked as a quote instead, and this call
                raises. Left out of the request when ``None``, in which case the
                platform applies the organization's own approval rules.

        Returns:
            A :class:`pandas.DataFrame`. For ``SCAFFOLD`` / ``ANALOGUE`` /
            ``REACTION`` it is the descriptor-enriched ``results.csv``; for
            ``AVAILABLE_REACTIONS`` it has columns
            :data:`~deeporigin.utils.constants.ENUMERATOR_AVAILABLE_REACTIONS_COLUMNS`.

        Raises:
            DeepOriginException: If the execution did not complete successfully or
                no results could be parsed, or the platform refused the request
                (when it carried ``target_count`` or ``seed``, the message says
                which tool release accepts them).
        """
        dto = self._submit(self._make_payload(sync=True, approve_amount=approve_amount))
        self.update_from_dto(dto)

        if not is_success_status(self.status):
            raise DeepOriginException(
                title="Enumeration did not complete",
                message=(
                    f"Enumerator execution ended in {self.status!r} state "
                    f"(execution id {self.id!r})."
                ),
            )

        return self.get_results(dto)

    @beartype
    def get_results(self, dto: dict[str, Any] | None = None) -> pd.DataFrame:
        """Return this execution's results as a :class:`pandas.DataFrame`.

        Reads ``jobOutputs`` from ``dto`` (or fetches it via
        ``client.executions.get`` when omitted, e.g. after
        :meth:`~deeporigin.drug_discovery.execution.Execution.from_id`).

        Args:
            dto: Optional execution payload from ``executions.create`` /
                ``executions.get``. Passing it avoids an extra GET.

        Returns:
            A DataFrame of enumeration products (MMP / REACTION) or discovered
            reaction sites (AVAILABLE_REACTIONS).

        Raises:
            ValueError: If :attr:`id` is unset.
            DeepOriginException: If no results could be parsed.
        """
        exec_id = self._ensure_id()
        if dto is None:
            dto = self.client.executions.get(exec_id)  # ty:ignore[unresolved-attribute]
        job_outputs = dto.get("jobOutputs") if isinstance(dto, dict) else None
        if not isinstance(job_outputs, dict):
            job_outputs = {}

        if self._job_type == _AVAILABLE_REACTIONS:
            return self._available_reactions_dataframe(job_outputs)
        return self._enumeration_results_dataframe(job_outputs)

    @staticmethod
    def _available_reactions_dataframe(job_outputs: dict[str, Any]) -> pd.DataFrame:
        """Build a DataFrame of discovered reaction sites from ``jobOutputs``."""
        rows = [
            row
            for row in (job_outputs.get("available_reactions") or [])
            if isinstance(row, dict)
        ]
        columns = list(ENUMERATOR_AVAILABLE_REACTIONS_COLUMNS)
        if not rows:
            return pd.DataFrame({column: [] for column in columns})
        df = pd.DataFrame(rows)
        ordered = [c for c in columns if c in df.columns]
        extra = [c for c in df.columns if c not in ordered]
        return df[ordered + extra]

    def _enumeration_results_dataframe(
        self, job_outputs: dict[str, Any]
    ) -> pd.DataFrame:
        """Download and parse the enumerator ``results.csv`` into a DataFrame."""
        results = [
            row
            for row in (job_outputs.get("enumeration_results") or [])
            if isinstance(row, dict)
        ]
        if not results:
            raise DeepOriginException(
                title="No enumeration results",
                message="The execution returned no enumeration_results.",
            )
        first = results[0]
        csv_path = first.get("csv_file_path")
        if not csv_path:
            raise DeepOriginException(
                title="No results CSV",
                message="enumeration_results is missing csv_file_path.",
            )
        self._cap_hit = bool(first.get("cap_hit", False))

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = os.path.join(tmpdir, "results.csv")
            self.client.files.download(
                remote_path=csv_path,
                local_path=local_path,
            )
            return pd.read_csv(local_path)

    @classmethod
    def from_dto(
        cls,
        dto: dict[str, Any],
        *,
        client: DeepOriginClient | None = None,
    ) -> Self:
        """Construct an ``Enumerator`` from a tools execution DTO.

        Rehydrates the parent ligand and mode-specific inputs from ``userInputs``
        (falling back to ``inputs`` for older payloads). ``target_count`` and
        ``seed`` are restored when the execution recorded them and stay ``None``
        otherwise; the execution ``name`` is restored by the base class. The
        record holds the inputs as the platform resolved them, so a run that set
        neither can come back carrying the tool's own default ``target_count``,
        which :meth:`run` then sends explicitly.

        Args:
            dto: Execution payload (same shape as ``client.executions.get``).
            client: Optional API client. Uses the default if not provided.

        Returns:
            An ``Enumerator`` with ``id``, pricing fields, and domain inputs set.

        Raises:
            ValueError: If the stored inputs are missing a ligand SMILES, carry a
                missing/unknown ``job_type``, or record a ``target_count`` or
                ``seed`` that is not an integer within its accepted range.
        """
        instance = super().from_dto(dto, client=client)
        inputs: dict[str, Any] = dto.get("userInputs") or dto.get("inputs") or {}

        ligand_in = inputs.get("ligand") or {}
        smiles = ligand_in.get("smiles")
        if not smiles:
            raise ValueError(
                "Cannot rehydrate Enumerator: stored inputs have no ligand SMILES."
            )
        ligand = Ligand.from_smiles(str(smiles))
        if ligand_in.get("id") is not None:
            ligand.id = str(ligand_in["id"])

        job_type = str(inputs.get("job_type") or "")
        if job_type not in ENUMERATOR_JOB_TYPES:
            raise ValueError(
                "Cannot rehydrate Enumerator: stored inputs have an unknown "
                f"job_type {job_type!r}. Allowed: {sorted(ENUMERATOR_JOB_TYPES)}"
            )

        instance._ligand = ligand
        instance._job_type = job_type
        instance._replace_ix = _normalize_replace_ix(inputs.get("replace_ix"))
        instance._reaction_sites = inputs.get("reaction_sites")
        instance._radius = int(inputs.get("radius", ENUMERATOR_RADIUS_MIN))
        instance._max_fragment_size = int(
            inputs.get("max_fragment_size", _DEFAULT_MAX_FRAGMENT_SIZE)
        )
        instance._target_count = _restore_sampling_input(
            _TARGET_COUNT, inputs.get(_TARGET_COUNT), instance.id
        )
        instance._seed = _restore_sampling_input(_SEED, inputs.get(_SEED), instance.id)
        instance._cap_hit = None
        return instance
