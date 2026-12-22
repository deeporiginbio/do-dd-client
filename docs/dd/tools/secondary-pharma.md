# Secondary Pharmacology

Score ligands against a secondary-pharmacology panel with
[`SecondaryPharmacology`](../ref/secondary_pharma.md). See what's currently
in the panel with `SecondaryPharmacology.get_panel()`.

## Two execution modes on one class

`SecondaryPharmacology` wraps two mutually-exclusive scoring paths, selected
by `method` at construction:

`method` has no default — the two paths differ enough in cost and latency
that picking one should be deliberate.

- `method="ligand-ml"` — fast ML-based activity predictions across the panel,
  returned immediately. Use [`run()`](../ref/secondary_pharma.md).
- `method="docking"` — physically docks each ligand against the panel and
  scores the poses. Submitted as a background job — use
  [`start()`](../ref/secondary_pharma.md), then wait for it to finish.

`run()`, `start()`, and `watch()` are all available on every instance, but
only the one matching `method` works — the others raise immediately, telling
you which to call instead:

```mermaid
flowchart TD
    ctor["SecondaryPharmacology(method=...)"] --> choose{"Choose method"}
    choose -->|"&nbsp;method='ligand-ml'&nbsp;"| ml_run["run()<br/>fast ML prediction"]
    choose -->|"&nbsp;method='docking'&nbsp;"| dock_start["start()<br/>docking job"]

    ml_run -->|"&nbsp;completes&nbsp;"| ml_results["get_results()<br/>DataFrame, returned immediately"]
    ml_run -.->|"&nbsp;start() raises&nbsp;"| blocked(("ValueError"))

    dock_start -->|"&nbsp;submits&nbsp;"| dock_wait["wait() / watch()<br/>poll until complete"]
    dock_start -.->|"&nbsp;run() raises&nbsp;"| blocked
    dock_wait --> dock_results["get_results()<br/>DataFrame, from the platform"]
```

`get_results()` always returns a `pandas.DataFrame` regardless of method,
with a `method` column so a saved/exported result is still self-identifying.
On the docking path, allow a moment after `wait()`/`watch()` completes —
results land in the platform's data index rather than the immediate
response, the same as [`Docking.get_results()`](../ref/docking.md).

## Ligand-ML scoring

```{.python notest}
from deeporigin.drug_discovery import SecondaryPharmacology, Ligand

ligand = Ligand.from_smiles("CCO")
job = SecondaryPharmacology(ligands=[ligand], method="ligand-ml")
df = job.run()
```

`df` has one row per ligand × panel member: `uniprot_id`, `gene_name`, and
`p_active`. `ligand_id` should always be populated, even if `ligand` wasn't
registered with the platform beforehand.

See what's currently in the panel with `SecondaryPharmacology.get_panel()`:

```{.python notest}
SecondaryPharmacology.get_panel()          # first 10 members, with a count hint
SecondaryPharmacology.get_panel(full=True) # every member
```

Restrict to a subset of the panel with `uniprots`:

```{.python notest}
job = SecondaryPharmacology(
    ligands=[ligand],
    method="ligand-ml",
    uniprots=["P00533"],  # EGFR only
)
```

Passing `self_test=True` instead of `ligands` scores a test ligand
against the full panel using ML method, for checking scoring end to end.

`job.plot()` renders a heatmap of ligand × target, colored by score.

## Choosing panel members

`Panel` lists the panel with each member's family (`type`), structure and the
methods that cover it. The family comes from the tool's own panel, not from
the proteins in your project.

```{.python notest}
from deeporigin.drug_discovery import Panel

Panel.list()                      # every member
Panel.families()                  # each family with its member count
Panel.search("CYP")               # by accession, gene name or family
Panel.search(family="kinase")     # one family
Panel.search(method="ligand-ml")  # members a method covers
Panel.get("EGFR")                 # one member, by gene name or accession
```

Each call returns a `PanelSelection`, which shows as a table in a notebook.
Combine selections with `|` (either), `-` (without) and `&` (both), then pass
the result as `uniprots`:

```{.python notest}
selection = Panel.search(family="kinase") - Panel.get("EGFR") | Panel.get("CYP1A2")

job = SecondaryPharmacology(
    ligands=[ligand],
    method="ligand-ml",
    uniprots=selection,
)
```

`selection.uniprots` is the accession list and `selection.to_frame()` the
table. A selection is a fixed list: it does not change when the panel does.
Pass `version=` (a result row's `panel_version`) to any `Panel` call to read
the exact panel a run used. Family and methods are available for the current
panel; an earlier version lists its members and structures.

Members are found by accession or gene name; the panel has no other aliases.

## Docking

```{.python notest}
job = SecondaryPharmacology(
    ligands=[ligand],
    method="docking",
    effort=2,
    batch_size=30,
)
job.start()
job.wait()               # or `await job.watch()` in a notebook
df = job.get_results()
```

`df` has one row per docked pose: `pose_score`, `binding_energy`, and
`file_path`.

To get the docked structures themselves, use `job.get_poses()`. It downloads
every docked pose. When a result row records a panel receptor
(`receptor_file_path`), `get_poses()` also downloads that target protein once
per distinct receptor, verifies it against the row's `structure_sha256`, and
stores the local path on the pose as `pose.props["receptor_local_path"]`. Rows
from older runs without a receptor path still return a pose, but without that
property.

```{.python notest}
poses = job.get_poses()
if "receptor_local_path" in poses[0].props:
    protein_path = poses[0].props["receptor_local_path"]
```

If a downloaded protein file doesn't match the one the run used, `get_poses()`
raises an error instead of handing you the wrong structure.

To look at a docked pose in its target's pocket, use `job.show_panel_pose()` in
a notebook. Name the target by gene name or UniProt accession, and the ligand
with `ligand=` or `ligand_id=`. It opens an interactive 3D view:

```{.python notest}
job.show_panel_pose(ligand=ligand, gene_name="EGFR")
```

A ligand you ran live has its platform id once it has synced, so `ligand=` works.
For a reloaded run, pass a ligand from `job.ligands`, or a `ligand_id` from
`get_results()`.

`job.plot()` renders a heatmap colored by `binding_energy` (default) or
`metric="pose_score"`, auto-scaled to the run's own values unless you pass
`clim=(low, high)` -- a value outside it still renders, clipped to the
nearest edge color.

Check for gaps with `job.get_undocked_ligands()` (ligands with zero docked
poses) or `job.get_missing_pairs()` (specific ligand × target cells missing).
Once a docking run's results are loaded, `job.panel_version` names the exact
panel it ran against, and these checks use that panel.

Docking work is split into parallel batches automatically. `batch_size`
(default 30) caps how many ligand × target pairs go into each batch --
lower it for more parallelism, raise it to reduce per-batch overhead. A
single target's pairs always stay in one batch, even if that pushes it
over `batch_size`. Ignored on the ligand-ml path.

## All of a ligand's results

`get_results()` returns one execution's rows. To gather everything the panel
has on a ligand, whichever run produced it, ask by ligand instead.

Results are looked up by the ligand's platform id, so pass a ligand the
platform already knows -- one you have run, or one loaded back by id:

```{.python notest}
from deeporigin.drug_discovery import LigandSet, SecondaryPharmacology

ligands = LigandSet.from_ids(["<ligandId>"], download=False)

# Both methods in one table, with a leading `method` column:
df = SecondaryPharmacology.fetch_results(ligands)

# Or just one of them:
ml = SecondaryPharmacology.fetch_results(ligands, method="ligand-ml")
poses = SecondaryPharmacology.fetch_results(ligands, method="docking")
```

Accepts a `Ligand`, a list, or a `LigandSet`, and starts no execution. A ligand
built from SMILES in this session has no id yet and comes back as an empty
table -- `run()` and `start()` register their ligands, so a ligand you have run
works from then on, in this session or a later one.

The columns are the same whichever method answered: a method that produced no
rows leaves its own columns empty rather than dropping them, so `pose_score`
and `p_active` are always there to read.

Results are kept, not replaced, so a ligand run twice has two sets of rows.
Only the newer of each ligand and panel member is returned, so a repeated run
reads as one table rather than two. Pass `latest=False` for the full history:

```{.python notest}
history = SecondaryPharmacology.fetch_results(ligands, latest=False)
```

Every row says which run wrote it -- `measured_at`, `compute_job_id` and
`tool_version` -- so a history can be ranked or grouped another way. Docking
rows also carry `panel_version`, which tells runs from different panels apart;
ligand-ml rows do not record a panel version.

## Working with existing runs

```{.python notest}
from deeporigin.drug_discovery import SecondaryPharmacology

# By execution id:
job = SecondaryPharmacology.from_id("<executionId>")

# Or the most recently created SecondaryPharmacology run:
job = SecondaryPharmacology.from_last_run()

job.sync()
df = job.get_results()
```

`from_dto`/`from_id`/`from_last_run` restore `method`, `ligands`, `uniprots`,
`effort`, and `self_test` from the stored execution inputs. `uniprots` of a
loaded run cannot be changed — call `duplicate()` first to get an editable
copy, validated against the current panel.

Don't know the execution id? List every past run, newest first:

```{.python notest}
runs = SecondaryPharmacology.list(status=["Completed"])
ml_runs = [r for r in runs if r.method == "ligand-ml"]
dock_runs = [r for r in runs if r.method == "docking"]
```

