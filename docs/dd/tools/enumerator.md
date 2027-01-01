# Enumerator

Generate [analogue :octicons-link-external-16:](https://en.wikipedia.org/wiki/Structural_analog) libraries
from a parent [`Ligand`](../ref/ligand.md) on the Deep Origin platform.

To run it you need:

- a parent `Ligand` (built from a SMILES string)
- a `job_type` that picks the enumeration mode (see the table below)
- the inputs that mode requires (e.g. atom indices for matched-molecular-pair
  ([MMP :octicons-link-external-16:](https://en.wikipedia.org/wiki/Matched_molecular_pair_analysis)) modes)

Create an `Enumerator`, call `run()`, and get a `pandas.DataFrame` of results
back. `run()` blocks until the job finishes, so you must be
[authenticated](../../how-to/auth.md) before calling it.

## Modes

The tool exposes four `job_type` values:

| `job_type` | What it does | Key inputs | Output |
| --- | --- | --- | --- |
| `SCAFFOLD` | MMP: grow a fragment at one attachment atom | `replace_ix` (one atom index) | products CSV |
| `ANALOGUE` | MMP: swap a connected fragment | `replace_ix` (one or more indices) | products CSV |
| `AVAILABLE_REACTIONS` | Discover named-reaction sites on the parent | none | reaction-site table |
| `REACTION` | Enumerate products against the [Enamine :octicons-link-external-16:](https://enamine.net/) fragment library | `reaction_sites` | products CSV |

`SCAFFOLD` and `ANALOGUE` are the two MMP flavors, both
backed by [CReM :octicons-link-external-16:](https://github.com/DrrDom/crem). `AVAILABLE_REACTIONS` is a
discovery step (it writes no CSV); its
output feeds `REACTION`.

The two workflows below are independent — pick MMP *or* reaction enumeration:

```mermaid
flowchart TD
    L["Parent Ligand (from SMILES)"] --> Q{"Choose job_type"}

    Q -->|"SCAFFOLD (replace_ix = 1 atom)"| S["Grow a fragment at<br/>one attachment atom"]
    Q -->|"ANALOGUE (replace_ix = 1+ atoms)"| A["Swap a connected fragment"]
    Q -->|"reaction workflow"| AR["AVAILABLE_REACTIONS<br/>(discover reaction sites)"]

    S --> P["products DataFrame"]
    A --> P

    AR --> RS["reaction-site table"]
    RS -->|"pick rows, pass as reaction_sites"| R["REACTION<br/>(enumerate vs Enamine library)"]
    R --> P
```

## MMP enumeration (SCAFFOLD / ANALOGUE)

MMP modes take explicit RDKit atom indices (`replace_ix`) marking the enumeration
site. `SCAFFOLD` grows a new fragment at a single attachment atom; `ANALOGUE`
replaces a connected fragment defined by one or more atom indices.

```{.python notest}
from deeporigin.drug_discovery import Enumerator, Ligand

parent = Ligand.from_smiles("Brc1ccccc1")

# Grow a fragment at atom 0
scaffold = Enumerator(ligand=parent, job_type="SCAFFOLD", replace_ix=0)
df = scaffold.run()
df.head()
```

Tune the CReM search with `radius` (1-5) and `max_fragment_size` (1-15):

```{.python notest}
analogue = Enumerator(
    ligand=parent,
    job_type="ANALOGUE",
    replace_ix=[0, 1],
    radius=2,
    max_fragment_size=8,
)
df = analogue.run()
```

The returned DataFrame is the descriptor-enriched `results.csv`: enumeration
metadata columns plus RDKit descriptors (`molecular_weight`, `hbond_donor_count`,
`hbond_acceptor_count`, `logp`, `tpsa`, `rotatable_bond_count`). After a run,
`enumerator.cap_hit` says whether the run found more products than it returned
and dropped the surplus; see
[Limiting and repeating a run](#limiting-and-repeating-a-run).

## Reaction enumeration (AVAILABLE_REACTIONS then REACTION)

Choosing valid reaction sites by hand is error-prone, so run `AVAILABLE_REACTIONS`
first to discover them. Each row gives a `reaction_id`, `reaction_name`,
`reactant_role`, and the `atom_indices` of the matched site.

```{.python notest}
sites = Enumerator(ligand=parent, job_type="AVAILABLE_REACTIONS").run()
sites
```

Pick the rows you want and pass them verbatim as `reaction_sites` to a `REACTION`
run:

```{.python notest}
df = Enumerator(
    ligand=parent,
    job_type="REACTION",
    reaction_sites=[
        {"reaction_id": "suzuki", "reactant_role": "core_halide", "atom_indices": [0, 1]},
    ],
).run()
df.head()
```

`REACTION` accepts up to 16 sites. Each site must match a hit returned by
`AVAILABLE_REACTIONS` on the same parent, otherwise the tool rejects the request.

## Limiting and repeating a run

The tool applies its own limit to the number of products it returns. Two optional
inputs let you set that limit and make the result repeatable. Both apply to
`SCAFFOLD`, `ANALOGUE` and `REACTION`; `AVAILABLE_REACTIONS` uses neither, and
setting one for it raises a `ValueError`.

| Input | Accepted values | What it does |
| --- | --- | --- |
| `target_count` | an integer from 1 to 10,000 | Number of products to return |
| `seed` | an integer from 0 to 4,294,967,295 | Seed of the sampling that picks the products to keep |

Both values must be plain Python `int`s. A NumPy integer (an element of a NumPy
array, a value from `numpy.random.Generator.integers`, or one read out of a
pandas column) is refused by the type check, so wrap a computed value in
`int(...)`.

A run returns `target_count` products whenever the tool can find that many
distinct ones for your parent. A shorter result means the tool ran out of
distinct products within the search it makes for one run. That is not a promise
about other parents, sites or settings, and it does not show that the parent was
enumerated exhaustively. Compare `len(df)` with your own `target_count` to see
which of the two you received.

`cap_hit` reports whether products were left out. It is `True` only when the
tool found more products than `target_count` and dropped the surplus, so the
products returned are a sample of a larger set. It is `False` when everything
the tool found was returned: an exact fit with nothing left over, and a shorter
result that ran out of products, both leave it `False`.

When more products are available than a run returns, the ones kept are an
arbitrary sample rather than a chemistry-aware selection, and `seed` makes that
sample repeatable: the same parent, the same inputs, the same `seed`, the same
tool version and the same fragment library return the same products. A different
`seed` then picks a different sample. A `REACTION` run in which only one site
contributed products (a single site, for example) keeps the same partners
whatever you pass. For `SCAFFOLD` and `ANALOGUE`, a run that came back short is
not promised to be the same for every seed, because the seed also governs which
candidates the tool draws.
If you leave `seed` unset the tool chooses one per execution, so two separate
runs can return different samples. A newer tool version or a refreshed fragment
library can also move the products of one seed, so pin `tool_version` to a full
version when you need results to stay comparable across sessions.

```{.python notest}
analogue = Enumerator(
    ligand=parent,
    job_type="ANALOGUE",
    replace_ix=[0, 1],
    target_count=500,
    seed=7,
)
df = analogue.run()
# len(df) is 500 when the library holds that many analogues, and cap_hit is
# True when it held more than that.
print(len(df), analogue.cap_hit)
```

Both inputs are sent only when you set them, so a call that sets neither is
unchanged and works with any enumerator tool version. Setting either one needs
enumerator 1.1.27 or newer: an older version rejects the whole request, naming
`target_count` and `seed` as properties it did not expect. The SDK pins
the enumerator by major version and so runs the newest release of that line,
which picks the inputs up as soon as a release carries them; pass `tool_version`
yourself to run a specific one. When the platform refuses a request that sets
either input, the error keeps the platform's own message and adds which release
accepts them, as a hint to check against that message.

To recognise a run later, set a `name` before calling `run()` (for example
`analogue.name = "site-1"`). The name is stored with the execution.

## Existing executions

Reconstruct an `Enumerator` from an existing tools execution ID (for example to
re-fetch results in a later session):

```{.python notest}
enum = Enumerator.from_id("<executionId>")
df = enum.get_results()
```

To re-fetch results from the most recently created `Enumerator` run without its
ID, use `from_last_run()`:

```{.python notest}
enum = Enumerator.from_last_run()
df = enum.get_results()
```

If you already have the execution payload from `client.executions.get`, use
`Enumerator.from_dto(dto)` instead. A reconstructed `Enumerator` carries the
`target_count`, `seed` and `name` the execution recorded, and `get_results()` sets
`cap_hit` again from the stored result. The execution record holds the inputs as
the platform resolved them, so a run that set neither input can come back with
the tool's own default `target_count` rather than `None`; re-running such an
object sends that value explicitly.

See the [API reference](../ref/enumerator.md) for the full signature.
