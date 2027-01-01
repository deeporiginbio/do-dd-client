# Candidate workflow

Find and prepare analogues of a hit molecule on the Deep Origin platform. One
`CandidateWorkflow` chains a similarity search of compound libraries, an
enumeration of analogues around the hit's substituents, assembly and budgeting
of what both find, registration of the candidates as ligands of your project,
constrained docking in shards, and ranking by docking pose score. Every
candidate that leaves the chain is counted with a reason, what a run would do
and cost can be read before anything is registered or paid for, and a run that
stops can be resumed.

To run it you need:

- a project (pass `project_id`, or use the project of your client)
- a prepared [`Protein`](../ref/protein.md) and the [`Pocket`](../ref/pocket.md)
  to dock into, set up as for
  [constrained docking](docking.md#constrained-docking)
- a reference ligand, the hit, with a structure file on the platform as for
  constrained docking, and `reference_pose`, a 3D pose of the hit
- a `core`: the part of the hit to keep, as a simplified molecular-input
  line-entry system (SMILES) string with `core_format="smiles"`, or, by default,
  as a
  [SMILES arbitrary target specification (SMARTS) :octicons-link-external-16:](https://www.daylight.com/dayhtml/doc/theory/theory.smarts.html)
  pattern. The groups of the hit outside the core are the positions that are
  enumerated.
- a `budget`: an upper bound on the number of candidates that are registered and
  docked, from 1 to 100,000
- a `run_id` that you choose and keep
- a cost cap, `max_cost`, which you pass to `run()`

The calls that talk to the platform need you to be
[authenticated](../../how-to/auth.md).

The errors this page names are imported from `deeporigin.exceptions`:

```python
from deeporigin.exceptions import (
    ApprovalError,
    RegistrationError,
    RunMismatchError,
    StageError,
    TokenExpiryError,
)
```

!!! tip "Notebook"
    The `docs/notebooks/clean/candidate-workflow.ipynb` notebook runs, on your
    machine and without authentication, the steps that cost nothing: assembling
    the candidates, the reason each row is removed, and the screen of the docking
    input.

## Choose a run id and keep it

The run id names the run. Every step of the chain is an execution on the
platform whose name is made from the run id and the step's inputs, and the
ligands the run registers carry it too. Calling again with the same run id and
the same inputs finds that work and carries on from it. There is no state file:
the platform is the only memory.

Generate an id once, paste it into your notebook cell, and leave it there:

```{.python notest}
import uuid

print(str(uuid.uuid4()))  # run this once, then paste the printed value below
```

```{.python notest}
RUN_ID = ...  # the id you printed above, pasted once and kept
```

Use your own id. Two people who run the same inputs under one id work on one
run: the second adopts the first one's executions, and what the first confirmed
counts against the second's cap. With different inputs the second call raises
`RunMismatchError`.

```{.python notest}
from deeporigin.drug_discovery import CandidateWorkflow

protein = ...  # a prepared Protein, as in the constrained docking page
pocket = ...  # its Pocket
hit = ...  # the hit, as a Ligand with a structure file on the platform
hit_pose = ...  # a 3D pose of the hit, as a Ligand

workflow = CandidateWorkflow(
    protein=protein,
    pocket=pocket,
    reference_ligand=hit,
    reference_pose=hit_pose,
    core="c1ccc(NC(=O)c2ccccc2)cc1",
    core_format="smiles",  # the default is SMARTS
    budget=500,
    run_id=RUN_ID,
)
```

The hit needs a structure file on the platform, as it does for constrained
docking (the [docking page](docking.md#constrained-docking) builds it with
`Ligand.from_id(pocket.ligand_id)` when the pocket comes from a crystal
ligand). A ligand made from a SMILES string alone may have none. `run()` checks
the hit, the protein, the pocket and the reference pose before it does anything,
so a run that could never dock stops with a `ValueError` that names the
argument, and no ligand is registered. The protein needs an id on the platform
or a way to be registered, and the pocket needs a center and a box size or a
volume.

The id has 8 to 64 letters, digits and hyphens, and its first 8 characters are
letters or digits (a `str(uuid.uuid4())` qualifies). Two run ids of one project
must differ within their first 8 characters, because the names of the
executions, the names of the registered ligands and the tag of the run carry
only those 8: `experiment-1` and `experiment-2` build the same names, and a
`str(uuid.uuid4())` for each run keeps them apart. It is required on purpose:
an id that only lives in the memory of a kernel is gone when the kernel
restarts, and a run that cannot find its earlier executions would quote and pay
for the chain again. If you do lose it,
[`find_runs`](#if-something-stops) lists the runs of a project.

Building the workflow checks the arguments and makes no request. Each of these
fails here with a `ValueError`:

- an argument that is of the wrong type or outside its range. The message names
  it. The protein, the pocket and the reference pose are the exceptions: they
  are not type-checked here, and `run()` checks them before it does anything;
- a core that does not match the hit;
- a core that matches the hit in more than one place, so the atoms it covers
  are ambiguous. The message says to make the core more specific, or to call
  [`attachment_sites`](#using-the-pieces-on-their-own) yourself with
  `allow_multiple_matches=True`, an argument it takes and the workflow does not,
  to see which match would be used;
- a hit of more than one component, such as a mixture. A `Ligand` built from a
  salt drops an inorganic counter-ion before the workflow sees it, so this is
  about a hit whose components are both organic;
- a hit with no group outside the core, which leaves nothing to enumerate.

## What costs money

The workflow confirms only docking executions, and only within `max_cost`. It
never confirms a search or an enumeration itself, and one that the platform
parks as a quote is cancelled and refused. Both are created with an approve
amount of 0, so a search or an enumeration that becomes priced is parked as a
quote, instead of being confirmed by the platform under the approval rules of
your organization, outside `max_cost`.

- **Every docking execution is quoted first**, a single ligand included. A quote
  costs nothing and nothing runs until the call confirms it.
- **Nothing is confirmed until the quotes fit.** The total of a round's quotes,
  added to what the run has already committed, must fit under the `max_cost`
  you pass. If it does not, nothing of that round is confirmed and `run()`
  raises `ApprovalError`; what earlier rounds and earlier calls committed
  stands.
- **`max_cost` is required and has no default.** It bounds the sum of the quotes
  the run confirms, for the run id as a whole, so a resumed run cannot spend it
  twice. The SDK compares the platform's quotes with `max_cost` and has no
  other source for what a run will be charged.
- **Nothing is registered or docked until you call `run(max_cost=...)`.**
  `plan()` runs the free steps only.
- **An estimate can stop a run before it registers anything.** When you pass
  `unit_price` (the price of docking one candidate, in the unit of your quotes)
  to `plan()` or `run()`, or planned with `probe_price=True`, `run()` refuses
  before it registers a single ligand if the estimate, the price times the
  number of candidates, is already above `max_cost`. Without an estimate it logs
  a warning before the first write that says how many ligands it is about to
  register, in which project and under which cap. The estimate is not the limit:
  the quotes of the docking executions are.
- **The workflow has no undo step for registration.** It creates a project
  ligand for every candidate and never removes one. A ligand can be deleted by
  hand (for example with `client.entities.delete`), one at a time, but deleting
  is not a clean undo: registering the same structure again brings the deleted
  ligand back, as a new version that is not deleted, under the new name and
  tags (see the look-up under [If something stops](#if-something-stops)). Check
  the estimate and your project's ligand limit first (see [Limits](#limits)).

## Plan first

`plan()` runs the free steps: the searches and the enumerations (in parallel),
the assembly of at most `budget` candidates, and a local screen for structures
the docking tool would reject. It registers no ligand and confirms nothing. The
only quote it can make is the probe of `probe_price=True`, which it cancels.
What it finds is kept, so a later `run()` does not repeat it.

```{.python notest}
plan = workflow.plan(probe_price=True)

plan.candidates       # the candidates a run would register and dock
plan.n_shards         # how many docking executions the first round makes
plan.estimated_cost   # an estimate, or None when no price source was given
plan.estimate_basis   # where it comes from
plan.warnings         # things to know before running
```

The estimate is an estimate, and `estimate_basis` says where it comes from:
`caller unit price` when you passed `unit_price=`, or `probe quote` when
`probe_price=True` asked the platform to quote docking the hit alone and then
cancelled that quote. A probe needs the hit, the protein and the reference pose
to be on the platform already and the pocket to give a docking box, and it can
read zero, in which case there is no estimate and the basis is
`probe quote read 0`. Without either source the
estimate is `None` and the basis is `unavailable`. If the probe fails, the call
stops with a `StageError` that says nothing was spent; when the platform stored
the quote before the answer was lost, one named `quote-probe-` followed by the
first eight characters of the run id is parked and costs nothing, and
`client.executions.cancel` cancels it.

`n_shards` and `estimated_cost` both count the first round of shards over the
candidates. The further rounds that dock the ligands that came back without a
score again (`DockingSettings.max_gap_rounds`) add to them, so a run can make
more executions and commit more than the plan says. What bounds the spending is
the cap you give `run()`.

Read the stage table before you run. Every stage reports what went in and what
came out, and every row that left is counted under a reason:

```{.python notest}
import dataclasses

import pandas as pd

pd.DataFrame([dataclasses.asdict(stage) for stage in plan.stages])
```

| Column | Meaning |
| --- | --- |
| `stage` | `decompose`, `search`, `enumerate`, `assemble`, `prescreen`, then after a run `register`, `dock`, `rank` and `annotate` |
| `n_in`, `n_out` | Rows (or, for the searches and enumerations, executions) that entered and left the stage |
| `n_dropped` | Rows removed by a rule |
| `n_failed` | Rows that were tried and could not be done |
| `n_skipped` | Rows deliberately not attempted, for example because of the cost cap |
| `reasons` | Reason code to number of rows. The counts add up: `n_in = n_out + n_dropped + n_failed + n_skipped`, and the reasons add up to the rows that did not come out |
| `notes` | Remarks that are not row counts, for example `capped:s1` (an enumeration reached its limit, which is the count it was asked for or, when none was set, the tool's own, and more products exist), `truncated:ECFP4` (a search the tool cut short), `below_target:s1` (an enumeration returned fewer products than it was asked for without saying it was cut short), `empty_result:MCS` and `no_rows:<library>` (a step or a library that returned nothing), `adopted:2` (executions found on the platform instead of created), `check:unsupported_element=1` (how many structures failed that check) or `retracted:3` (ligands that left the final batch of an earlier call) |

The reasons you will meet:

| Reason | What it says |
| --- | --- |
| `duplicate` | A row was merged into another of the same structure. Counted, not listed one by one: `duplicate_count` and `sources` record it |
| `unparsable_structure` | The structure is missing, cannot be read, is too large, or has no carbon atom |
| `unsupported_notation` | The structure carries a SMILES extension block, such as enhanced stereo. It is dropped, because removing the block would change what the stereo means |
| `excluded_known` | The hit itself, or a structure you asked never to propose |
| `property:<window>`, `missing_property` | A property window was not met, for example `property:logp <= 5`, or a value needed for a window is missing |
| `fixed_core_lost` | The candidate does not contain the core it must keep. By default (`fixed_core_scope='enumeration'`) only the enumerated products are held to it; `'all'` holds the library hits to it as well |
| `below_budget` | It passed every check but did not make the cut to `budget` |
| `dock_preflight_rejected` | The local screen found that the docking tool would reject the structure (stage `prescreen`), or the tool rejected it when the execution was created (stage `dock`). Both are listed in `workflow.dropped` with the failing check in the `detail` column; the second also stays in `workflow.candidates` with `dock_status` `failed`, and the dock stage counts each check in a note (`rejected_check:<name>=<n>`) |
| `registration_unresolved` | A candidate could not be matched to a project ligand. `run()` lists it in `workflow.dropped`. A table with such a row that is given to the docking step on its own (see [Using the pieces on their own](#using-the-pieces-on-their-own)) keeps the row, which ends `skipped` with this reason and counts as a gap |
| `execution_failed` | A search or an enumeration failed, after the attempts allowed |
| `no_pose`, `cost_cap`, `ingestion_pending` | A candidate was docked and got no pose, it was not docked because of the cap, or its results were not stored in time |
| `update_failed`, `annotate_skipped_existing` | Annotation: a rename that failed, or a ligand the run did not create (one the project already had, or one that a create of the run merged into) that was left alone |

`workflow.dropped` lists the candidates that were removed, one row each, with
the columns `smiles`, `source`, `stage`, `reason` and `detail`.

## Run with a cap

```{.python notest}
MAX_COST = ...  # the most you will commit to docking, in the unit of your quotes

final = workflow.run(max_cost=MAX_COST)
```

`run()` goes through these steps in order and returns the final batch, best
first:

1. the free steps and the local screen of `plan()` (kept from an earlier call,
   or found on the platform by name, or created);
2. the estimate check described above, when a price is known;
3. registration of every candidate as a ligand of the project;
4. docking in shards, each created as a quote first, confirmed only within the
   cap, then read back by ligand;
5. ranking on the pose score;
6. annotation of the ligands of the final batch that the run created.

If the quotes come to more than what is left under the cap, `run()` raises
`ApprovalError` before anything of that round is confirmed. It carries
`quoted`, `committed` and `cap`; `committed` is the total of the quotes the run
has already confirmed, in this call or an earlier one, together with the quotes
of executions the platform cancelled after a confirmation that never finished
(see [below](#if-something-stops)), and it is zero only when nothing of the run
has been confirmed yet. To go on, raise `max_cost` and call
`run()` again
with the same run id: the shards that already ran are found again, and the
others are quoted again at no cost. Lowering `budget` or changing what is docked
changes the shards that the run id already names, so once docking has started it
needs a new run id.

Shards are confirmed a few at a time (`DockingSettings.max_parallel_shards`).
If a shard no longer fits under the cap when its turn comes, it and every later
shard are cancelled before they start. `run()` returns, the candidates of those
shards show `dock_status` `skipped` and `dock_reason` `cost_cap`, and a warning
names the cap. Raise the cap and call again to dock them.

## If something stops

State lives on the platform, so a run that stops can be picked up again.

**Resume.** Build a `CandidateWorkflow` with the same run id and the same inputs
and call `run(max_cost=...)` again. The searches, the enumerations and the
docking executions are found by name and adopted, the ligands are found again
and nothing is created twice, and only docking that has no result is quoted
again. A run that is fully docked spends nothing, also under a lower cap. If an
input changed, the names no longer match and the call raises `RunMismatchError`.
The shard size is not part of the names, so a call whose layout plans the same
shards (the parts of an earlier split included) adopts them and pays nothing
twice. A size that plans different shards finds another shard at the same
position and raises `RunMismatchError` before anything is created, unless every
earlier attempt at that position is dead (rejected when it was created, a quote
that failed, or one cancelled before it ran; an execution cancelled after a
confirmation that never finished is not dead, because it may have been
charged): then nothing is protected and the shard is created at the new size. The message names `shard_size`, because
restoring it costs nothing while a new run id pays for every shard again.

The settings that define the pool (`budget`, `shares`, `exclude`, the property
filters and the fixed core) are checked too. Once the run has docked, a call
raises `RunMismatchError` before anything is registered when more of its
candidates than the registration tolerates (more than two, and more than
`max_unresolved_fraction` of all candidates; with a fraction of 0, any) have no
ligand in the project, and the error lists those settings, because the platform
keeps a hash of the inputs and not their values. The other cause it names is a
look-up that cannot match a candidate the project does hold, which happens when
the platform treats two candidates of the pool as one molecule; if the settings
are unchanged, that is what it is. Raising `max_unresolved_fraction` above the
share the message gives registers those candidates again, and each create merges
into the ligand the run already has for the candidate that shares its molecule,
so the call also needs `RunLimits.allow_ligand_merges`: without it, the call
stops after the first such merge (see [If something stops](#if-something-stops)),
before anything is docked. A smaller change is not caught
there: any new ligands are registered and the docking step then refuses the
shards the run does not hold. Restore the
input, or start a new run with a new run id (the ligands the first run
registered are then found as ligands the project already has).

`seed` is not among them. It only varies a diversity pick that has no score to
start from, and every candidate here is scored by its similarity to the hit, so
changing it does not change the pool. Change `budget`, `shares`, `exclude` or
the property windows for another selection, and `enumeration.seed` to have a
site sample other products.

**A lost run id.** `CandidateWorkflow.find_runs` is read-only and lists the runs
of a project with their state and committed cost:

```{.python notest}
CandidateWorkflow.find_runs(project_id="<project id>")
```

The result has one row per run, oldest first: `run_id`, `run8`, `n_executions`,
`first_created`, `states`, `committed_cost` and `n_docking`.

**Status and cancel.** `workflow.status()` lists the run's executions and
derives its state from them without creating anything: `not_started`,
`running`, `awaiting_approval` (a docking execution is parked as a quote) or
`finished`. `finished` covers completed, failed and cancelled executions alike,
because the executions alone cannot say why a run ended: read `has_gaps` and the
stage counts. The `has_gaps` a run establishes covers the candidates that ended
`failed` or `skipped`, and not one whose result is only not readable yet
(`pending`), because calling again reads it; a deep status cannot tell the two
apart, so it counts that one too and says so in a note: a docking execution
that finished a moment ago may not have its results stored yet, so call it
again before treating those candidates as failed. It also carries `committed_cost`, `quoted_cost`, `free_docked`
and the executions. `workflow.status(deep=True)` reads the docking results too
and is slower. `workflow.cancel()` cancels every execution of the run that can
still be cancelled, parked quotes included. An enumeration the service has taken
cannot be cancelled and finishes by itself, which the notes say; one that is
parked as a quote has not been taken and is cancelled like any other quote, and
an execution that was already confirmed may still be charged for what it used. `cancel()` does not stop a `run()` that is still going:
that call reads a cancelled shard as a gap and may quote and confirm it again
under the cap, so interrupt the call first and then cancel. These three calls
take the platform's listing at face
value: an execution that the listing does not show is not counted or cancelled,
and when only free steps are listed a note says that the listing shows no
docking execution, which is not the same as saying that none exists.

**The access token.** The client reads its token once and never refreshes it.
`plan()` and `run()` refuse to start when the token has less than 8,100 seconds
left by default (a second `plan()` on one instance makes no start check: the
free steps already ran, so it makes no request): 7,200 (`RunLimits.min_token_seconds_at_start`) plus a margin of
900 (`token_margin_seconds`). No new execution is created or confirmed once the
token would expire within the margin. That raises `TokenExpiryError` early, not
a platform error half way. Get a new token, build a new client and call again
with the same run id: executions that were already created keep running and are
picked up. If a token has no readable expiry the check is off and a warning says
so once.

**Ctrl-C.** An interrupt ends the call with a `StageError` that names the run
id, during the free steps, registration, docking, ranking and annotation alike.
Executions that were already created keep running on the platform, and a docking
execution that was already confirmed costs what it costs. Ligands that were
already registered stay in the project and are found again. Quotes that were
parked are not cancelled, which costs nothing, and the next call adopts them.
The one exception is a confirmation that was being sent when the call stopped:
the platform may have accepted it, so that its execution runs and is billed, and
the next call adopts that execution too. Call `run()` again with the same run
id.
Waits are made in slices of up to 60 seconds, so a plain script may need a
moment to exit after Ctrl-C. A request that is already in flight is not
cancelled: a new enumeration is created with one request, and a script that was
interrupted while it ran waits for that request when it exits, for up to 600
seconds, and for up to twice that when the answer is lost and the execution has
to be found again.

**A lost connection.** If the connection to the platform is lost, or the
platform answers with an error, while docking waits for an execution it has
confirmed or for its results to be ingested, the call stops with a `StageError`
that names the run id. The execution keeps running and is billed for what it
uses. Call `run()` again with the same run id: that execution is found, waited
for and read, and nothing is paid for twice. The wait for a search or an
enumeration is cut short in the same way; the step keeps running, and `plan()`
or `run()` called again with the same run id waits for it. Registration stops
the same way when the platform fails while ligands are being registered: the
ligands that were registered stay in the project and are found again, and
nothing was docked.

**Closing a workflow.** A workflow keeps a connection of its own, named after
its run id, until it is closed. A process that builds many workflows should
close each one it has finished with, by calling `workflow.close()` or by
building it in a `with` block. The tables it holds stay readable, and a call
that needs the platform fails after it is closed, so build a new workflow with
the same run id to go on with the run. A workflow built again with the same run
id in the same process shares that connection, so close one only when no other
workflow of its run is still in use. The shared connection takes the retry
settings, the timeout, the recording flag, the tag and the billing tag of the
client the latest workflow was built with, so the last workflow built for a run
id decides them for all of its workflows; a workflow that is refused because the
run id is bound to another project changes nothing.

**A listing that lags.** A run finds its executions, and counts what it has
spent, from the platform's listing of the run. If that listing does not show an
execution the run has just created or found, `run()` stops with a `StageError`
that names the run id and the missing execution ids, before it registers or
confirms anything: a run that cannot see its own work would create and quote it
again. Wait a moment and call again with the same run id.

The same rule covers docking. The listing is read again after the candidates are
registered and must still show every execution it showed at the start of the
call, free steps and earlier docking alike; during docking it must also show
every execution the call itself created. An answer that is not a list, or a
listing with fewer rows than it counts (a page smaller than the one asked for),
is refused the same way and is never read as "the run has no executions". In
every case nothing more is confirmed, and what the call has confirmed stays
counted against the cap: the committed cost is never read lower than what this
call confirmed. Wait a moment and call again with the same run id.

**A confirmation that never finished.** If the process that was confirming a
docking execution dies, the platform leaves the execution claimed, and closes it
when someone cancels it, with a reason that says the confirmation never
finished. The platform cannot say whether the organization was charged before
the process died, and the execution shows no billing transaction either way, so
the workflow counts its quote as committed: the committed cost and the cap
include it, a call under a cap with room for one shard stops with
`ApprovalError` instead of confirming the same shard again, and `status()` lists
the execution id in its notes. Check billing for those ids. If the organization
was not charged, raise `max_cost` and call again with the same run id.

**A look-up that cannot be trusted.** Registration looks up each candidate's
structure before it creates a ligand, because a create that finds an existing
ligand is understood to merge into it and overwrite its name and tags. An answer
that is not a list of ligands stops the call with a `RegistrationError` before
anything is written. Before the first create, one structure that the project is
known to hold is looked up as a check,
unless an earlier look-up already found a ligand, the project holds none or
there is nothing to create, and a look-up that does not find it stops the call
the same way. When no ligand has been found yet and merges are not allowed
(`RunLimits.allow_ligand_merges` is false, the default), the first chunk is a
single row, and the requests go on carrying one row at a time until one of them
proves that the look-up sees what was written: each row's ligand is looked up
before the next request is sent. A look-up that cannot find a ligand the call
has just created stops it at once; a row that leaves no ligand at all proves
nothing, so the next row goes out on its own as well, and three such rows in a
row stop the call too. At most those few single-row writes are at risk. If a
create merges into a ligand the run
did not make, even one that a candidate of the call had already adopted,
registration stops after the chunk that did it (unless merges are allowed), with
the partial result, so one chunk is the most that can be affected. Find out why
the look-up missed the structure before calling again: the merged ligand is found
and used as it is.
A ligand that was deleted from the project is such a ligand: the look-up never
returns a deleted ligand, but a create of the same structure matches it and
brings it back, as a new version that is not deleted, under the new name and
tags. The call stops as for any merge, and the next call finds the ligand as it
is now.
Set `RunLimits.allow_ligand_merges` to accept merges and go on.

The look-up is by structure only: a ligand of the same structure that carries a
variant tag is found and used as it is (`existing`), although a create would
have made a ligand of its own. A candidate whose structure has more than
1,000 characters, the most the platform's look-up accepts, is not looked up
and not sent: it stays `unresolved`, and its detail says why.

**One live call per run id.** The platform does not keep execution names
unique. The workflow settles duplicates it can see, keeping the oldest one
whose quote was confirmed, or the oldest quote when none was, and cancelling its
own other quotes, but two callers working on one run id at the same moment cannot
be made fully safe: a twin that both of them confirmed is paid for twice. An
execution the platform has not quoted yet is kept only when nothing else can go
on, and a call that finds several executions of one name goes on with them in
that order too. Keep one.

**A docking execution that failed.** A failed execution can still hold poses
for some of its ligands, so the run never reads "failed" as "no results". It
reads the results by ligand and keeps every score it finds. Ligands that have no
score are the gap, and only those are docked again, in at most
`DockingSettings.max_gap_rounds` further rounds (2 by default), each one quoted
and checked against the cap like the first. A shard that failed with no pose at
all is docked again once at half the size, though never in shards of fewer than
4 ligands (the smallest `shard_size`), so a shard that small is docked again as
it was; if that fails the same way the run stops with a `StageError` that names
the executions. After a round that skipped ligands because of the cap no further
gap round runs, and the candidates without a score end `failed` with the reason
`no_pose`. They stay in `workflow.candidates`. A round whose executions all
completed and which leaves not one ligand of the run with a score is not
followed by another either: the results may be unreadable rather than missing,
so look at them before docking again. The candidates end the same way, and their
detail says so.

**An execution the platform has not quoted yet.** A create whose answer was
lost can leave an execution that is stored as created, with no quote. The next
call waits for it, for up to 15 minutes, and then reads it as the answer to a
create: it is quoted and confirmed like any other, or the tool rejected it and
it is handled as described next. If it is never quoted, the call stops with a
`StageError` that names it, and nothing was confirmed in that round (what the
run committed before stands): cancel it with `client.executions.cancel` and the
id in the message, then call again with the same run id, which makes a new
execution for the shard. A new run id pays for every shard again, the ones the
run has scored included.

**A ligand the docking tool refuses.** The tool checks every ligand when a
docking execution is created and rejects the whole execution for one it cannot
take, for example a structure with an element it does not support. Most of those
are removed beforehand by the local screen (`DockingSettings.prescreen`, on by
default) and counted as `dock_preflight_rejected` with the failing check in
`workflow.dropped`. For the rest, the run splits the rejected shard in halves,
which costs nothing because a rejected execution is never quoted, until the
ligands at fault are alone. They are reported (stage `dock`, reason
`dock_preflight_rejected`, one `rejected_check:<name>=<count>` note per check),
never docked again, and the rest of the shard is docked as usual. Two limits
turn a fault that hits everything into an error instead of a long search:
`DockingSettings.max_isolation_creates` bounds the executions made to find the
offenders in a round (that many for each shard of the round, so a larger round
may search for longer), and `DockingSettings.max_rejected_fraction` (0.05) stops
a round before anything is confirmed when more than that share of its ligands is
rejected. Up to two rejected ligands in a round never stop it, so a tiny run
does not need the fraction raised; a fraction of 0 allows none. A rejection that is
not about single ligands stops the call with the platform's text, and nothing
was spent.

Some of those checks, the ones for an element the tool does not support, for a
structure with metal atoms only and for a structure without 3D coordinates, also
run on the reference pose, and the tool's message does not say which input it is
about. When many ligands fail one of them, the stop says so: look at the
reference pose first (it needs 3D coordinates and elements the tool supports),
correct it, and call again with a new run id, because the run keeps the
rejections it found and does not make those requests again.

## Reading the result

`run()` returns the final batch: a copy of the `final_size` best candidates,
best first, with every column of the candidate table. The main ones are below;
the rest carry what a source wrote about a row (`library`, `search_mode`,
`site`, `parent_smiles`, the property values) and the bookkeeping of the
docking step (`pose_id`, `dock_execution_id`, `dock_round`).
`workflow.candidates` is the whole table at the latest stage, also after an
error, and
`workflow.ranked()` is every candidate that was ranked, best first, followed by
the scored candidates that were listed apart (docked without the constraint) and
are not ranked.

| Column | Meaning |
| --- | --- |
| `candidate_id` | Id of the candidate within the run |
| `duplicate_count`, `sources` | How many rows of the pool held this structure, and which sources they came from |
| `structure_key` | The normalised structure; the key of a candidate, and what is registered and docked |
| `source` | Where the surviving row came from: `search:ecfp4` (a search on extended-connectivity fingerprints, ECFP4), `search:mcs` (a search on the maximum common substructure, MCS), `search:<library>` (the search of a catalogue library, which scores by its own method) or `enum:<site>` |
| `selected_by` | Which part of the budget took it: `score` (the most similar rows, on `similarity`), `diversity`, `coverage` or `fill`, or `all` when the pool was no larger than the budget |
| `similarity` | Tanimoto similarity of the structure to the hit, on Morgan fingerprints |
| `ligand_id` | The platform ligand the candidate is registered as. Two spellings of one new molecule share a ligand, and a ligand is ranked once |
| `registration` | `created` (a ligand this run made and owns), `existing` (one the project already had, or one that a create of this run merged into) or `unresolved` |
| `dock_status` | `scored`, `failed`, `skipped` (not docked, for example because of the cap, or because the row has no ligand) or `pending` (not docked yet, or its results are not stored yet) |
| `dock_reason` | Why a candidate is not `scored`, as one of the reason codes above: `no_pose`, `cost_cap`, `dock_preflight_rejected`, `ingestion_pending` or `registration_unresolved` |
| `dock_order` | The order the candidates were given to the docking step, most promising first |
| `pose_score` | The best pose score of the ligand. **Higher is better** |
| `binding_energy` | The binding energy of that pose. **Lower is better**, and it only breaks a tie on `pose_score` |
| `dock_tool_version` | The version of the docking tool that scored the ligand. Scores of different versions are not comparable |
| `dock_constrained` | Whether the tool applied the constraint; see below |
| `rank` | 1 is the best `pose_score` among the candidates that count for ranking |
| `final` | Whether the candidate is in the final batch |

The budget is split between `score`, `diversity` and `coverage` as 0.5, 0.3 and
0.2 unless you pass `shares`; `fill` is what a share that could not be filled
hands on.

**The score.** `pose_score` is higher-is-better. Candidates are ranked on it
alone: the binding energy, which is lower-is-better, only breaks a tie, then the
candidate id. A score comes from one version of the
docking tool (`dock_tool_version`) and scores of different versions are not
comparable, so ranking scores from more than one version raises a `StageError`
unless you set `RunLimits.allow_mixed_tool_versions`.

**Constrained or free-docked.** Docking applies a constraint derived from the
reference pose. When the tool cannot apply it to a ligand it docks that ligand
freely and `dock_constrained` is false. Such a row is scored and counted, but it
is listed apart: it is not ranked and is not in the final batch, unless you set
`RunLimits(free_docked="rank")`. If every scored candidate was docked freely,
`run()` raises a `StageError` that says so, instead of returning an empty batch.
A row whose pose carries no flag has `dock_constrained` missing and is ranked.

**Annotation.** The ligands of the final batch that the run created are renamed
`<run_name>-<rank>`, with the rank padded with zeros to at least four digits, and tagged with the run name,
the hit they were derived from and the rank. A ligand counts as the run's own
when any candidate on it is `created`. A ligand that every candidate on it
reports as `existing` is never renamed or tagged, whatever its rank: it is one
the project already had, or one that a create of the run merged into, which the
registration has already given the name and tags of its candidate. Its rank is
in the returned table, and the log says how many candidates of the final batch
were left alone. A ligand that the run made and that a second candidate of the
run merged into is reported as `existing` by a later call unless an earlier call
annotated it, so a run whose final batch first reaches such a ligand on a later
call leaves it unannotated. The run name defaults to `run-` and the first 8 characters of
the run id, and the tag also tells a later call that the run annotated the
ligand. The platform accepts at most 256 characters in a ligand name, so a
`run_name` of more than 251 characters raises a `ValueError` when the workflow
is built, and fewer fit when `final_size` has more than four digits.

A later call settles on the final batch of the last call: a ligand of the run
that left the batch is given its candidate id back as a name and loses the run
and rank tags, keeping the tag that says what it was derived from, and the
annotate stage notes how many were taken back (`retracted:<n>`, and
`retraction_failed:<n>` for the ones the platform refused). A ligand that no
candidate of the run made is left alone here too. The take-back goes by the run name of the
call: if you change `run_name` between calls of one run id, the final batch is
named under the new name and the ligands that left it keep the names and tags
the old name gave them.

## Settings

Pass `SearchSettings`, `EnumerationSettings` and `DockingSettings` as `search=`,
`enumeration=` and `docking=`, and `RunLimits` as `limits=`. All fields are
keyword-only and the defaults are shown.

### `SearchSettings`

| Field | Default | What it does |
| --- | --- | --- |
| `modes` | `('ECFP4', 'MCS')` | Similarity methods: `ECFP4` (extended-connectivity fingerprint) and `MCS` (maximum common substructure). One search per mode over the libraries that score by fingerprint. A catalogue library, such as `onepot`, scores by its own method and is searched once whatever the modes are, so extra modes add nothing for it |
| `libraries` | `('enamine_real_synthons',)` | Libraries to search; see [Third-party library](#third-party-library) |
| `limit` | `1000` | Most hits one search returns, 1 to 100,000, and 1,000 for the search of a catalogue library, which is the most that library accepts. A larger limit is not refused: with `onepot` as the only library the workflow is built and that one search returns at most 1,000 hits |
| `threshold` | `0.4` | Lowest similarity a hit may have, 0 to 1. One number holds for every mode; a mapping of mode to number gives each mode its own cutoff and must name every mode of `modes`. It is not sent to a catalogue library, which has no fingerprint score |
| `tool_version` | `None` | Search tool version; `None` is the SDK's pin |
| `timeout_seconds` | `3600.0` | How long to wait for one free step. It bounds the wait for a search and for an enumeration that is already running. A new enumeration is created with one request that returns when it is done, which this setting does not bound: the SDK's limit for creating a tool execution, 600 seconds, does |

### `EnumerationSettings`

There is no wait of its own here. A new enumeration is created with one request
that returns when it is done, and the SDK's limit for creating a tool execution
(600 seconds) bounds that request, not `SearchSettings.timeout_seconds`. An
enumeration that is already running is waited for up to that setting.

| Field | Default | What it does |
| --- | --- | --- |
| `enabled` | `True` | `False` skips the enumeration |
| `job_type` | `'ANALOGUE'` | `ANALOGUE` or `SCAFFOLD`; see [Enumerator](enumerator.md) |
| `target_count` | `None` | Most products per site, 1 to 10,000; `None` leaves the tool's own limit |
| `seed` | `None` | Sampling seed; `None` lets the tool choose |
| `radius` | `1` | Environment radius, 1 to 5 |
| `max_fragment_size` | `10` | Most heavy atoms in an added fragment, 1 to 15 |
| `max_parallel_sites` | `1` | Sites enumerated at once |
| `tool_version` | `None` | Enumerator tool version; `None` is the SDK's pin |

`target_count` and `seed` are sent only when you set them, and they need
enumerator 1.1.27 or newer to be registered on the platform (see
[Enumerator](enumerator.md)). If the platform refuses a request that sets them,
the error keeps the platform's own message and adds which release accepts them.

### `DockingSettings`

| Field | Default | What it does |
| --- | --- | --- |
| `effort` | `None` | Docking effort, 1 to 5; `None` is the tool class's default |
| `constraint_energy` | `None` | Weight of the constraint; `None` is the tool class's default |
| `batch_size` | `None` | Ligands the tool handles at a time in one execution |
| `tool_version` | `None` | Docking tool version; `None` is the SDK's pin |
| `mcs_smarts`, `mcs_smiles` | `None` | A pattern that replaces the substructure derived from the reference; at most one |
| `shard_size` | `500` | Most ligands in one docking execution, at least 4 |
| `max_parallel_shards` | `2` | Confirmed executions running at once |
| `max_gap_rounds` | `2` | Times ligands without a score are docked again |
| `shard_timeout_seconds` | `21600.0` | How long to wait for one execution |
| `max_isolation_creates` | `400` | Executions that may be made to find rejected ligands, for each shard of a round |
| `max_rejected_fraction` | `0.05` | Share of a round that may be rejected before the round stops; up to two rejected ligands never stop it, and 0 allows none |
| `prescreen` | `True` | Screen candidates locally for the tool's input checks before registering |
| `allowed_elements` | `None` | Element symbols the local screen lets through; `None` is the SDK's copy of the docking tool's list |

### `RunLimits`

| Field | Default | What it does |
| --- | --- | --- |
| `ingestion_timeout_seconds` | `3600.0` | How long to wait for docking results to be stored |
| `max_free_step_attempts` | `2` | Executions of a search or enumeration that may fail before it stops (2 means one re-create) |
| `token_margin_seconds` | `900.0` | Safety margin of the token check |
| `min_token_seconds_at_start` | `7200.0` | Time the token must still be valid for at the start |
| `poll_interval_seconds` | `5.0` | Seconds between status checks |
| `max_unresolved_fraction` | `0.02` | Share of candidates that may end registration without a ligand, 0 to 1; more stops the run before docking, but two never do and 0 allows none |
| `ligand_headroom` | `None` | How many new ligands the project may take; more stops the run before the first write |
| `registration_chunk_size` | `500` | Candidates per registration request, 1 to 1000 |
| `cancel_quoted_on_stop` | `True` | Cancel parked quotes when the run stops on the cap or an error |
| `allow_mixed_tool_versions` | `False` | Rank scores from several tool versions |
| `allow_ligand_merges` | `False` | Go on registering after a create merged into a ligand the project already had (its name and tags are overwritten); the default stops after that chunk |
| `on_ingestion_timeout` | `'stop'` | `'stop'` ends the run with an error (a later call waits again); `'read_partial'` reads what is visible and leaves the rest `pending` |
| `free_docked` | `'list_apart'` | `'list_apart'` or `'rank'`; see [Reading the result](#reading-the-result) |

Other arguments of `CandidateWorkflow`: `final_size` (the size of the final
batch, 100 or `budget` when that is smaller), `seed`, `shares`,
`property_filters` (`None` uses `DEFAULT_PROPERTY_FILTERS`, an empty tuple
applies none), `exclude`, `run_name` and `client`.

`fixed_core` is the substructure a candidate must keep, one connected pattern;
`None` means the `core`. It is applied to the candidates and never sent to the
docking tool. The candidates are kept in a standardised form, in which a
sulfoxide written `S=O` reads `[S+][O-]` and a charged group is neutral. A
SMILES core is matched as written and in its own standardised form, so it can be
written the usual way; a SMARTS core is matched as written, so write the bond of
such a group as `~`. `fixed_core_scope` says who is held to it: `'enumeration'`, the
default, holds the enumerated products alone, so a library hit that does not
contain the core is still registered, docked and ranked (and, when the docking
tool cannot apply the constraint to it, listed apart as free-docked). Pass
`'all'` to hold the library hits to the core too. See the
[API reference](../ref/candidate_workflow.md).

## Using the pieces on their own

Each step of the chain is a function you can call by itself. These examples run
on your machine, with no connection to the platform.

Find the substituents of a hit outside its core. These are the positions that
the workflow enumerates, as groups of atom indices in the hit as written. The
core is matched against the hit as written too, so write the two the same way (a
sulfoxide as `S=O` in both, or as `[S+][O-]` in both):

```python
from deeporigin.drug_discovery.candidate_pool import attachment_sites

hit = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1"
core = "c1ccc(NC(=O)c2ccccc2)cc1"

sites = attachment_sites(hit, core, core_format="smiles")
assert sites == {"s1": (0,), "s2": (12, 13, 14, 15, 16, 17, 18, 19)}
sites
```

Assemble candidates from search and enumeration results. The tables below are
written by hand in the layout the tools produce; the adapters turn them into the
common candidate table, and `assemble_candidates` merges them, removes what
cannot be used, counts every row that leaves and cuts to the budget:

```python
import pandas as pd

from deeporigin.drug_discovery.candidate_pool import (
    assemble_candidates,
    enumeration_to_candidates,
    search_hits_to_candidates,
)

hit = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1"

hits = pd.DataFrame(
    {
        "smiles": [
            "Clc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1",
            "CCc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1",
            "not a structure",
            "COc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1",
            "Fc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1.Cl",
        ],
        "score": [0.81, 0.79, 0.50, 0.74, 0.70],
        "library": ["enamine_real_synthons"] * 5,
    }
)
products = pd.DataFrame(
    {
        "row_id": [1, 2, 3, 4],
        "smiles": [
            "Fc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1",
            "Cc1ccc(NC(=O)c2ccc(CN3CCNCC3)cc2)cc1",
            "Cc1ccc(NC(=O)c2ccc(CN3CCOCC3)cc2)cc1",
            hit,
        ],
    }
)

result = assemble_candidates(
    {
        "search:ecfp4": search_hits_to_candidates(
            hits, mode="ECFP4", parent_smiles=hit
        ),
        "enum:s1": enumeration_to_candidates(
            products, site="s1", parent_smiles=hit
        ),
    },
    hit_smiles=hit,
    budget=5,
    run_id="0b1f3c52-8d4e-4a6b-9c27-5e1a7d3f9b80",  # offline: it only names the candidates
)

(stage,) = result.stages
assert (stage.n_in, stage.n_out) == (9, 5)
assert stage.reasons == {
    "unparsable_structure": 1,
    "duplicate": 1,
    "excluded_known": 1,
    "below_budget": 1,
}
result.dropped[["smiles", "source", "reason"]]
```

The salt `Fc1ccc(...)cc1.Cl` and the free base from the enumeration are one
structure, so they are one candidate. The hit is excluded, and the one candidate
that did not make the cut of 5 is counted as `below_budget`. The candidates
are in `result.candidates`, in the order they would be docked, with a
`selected_by` column that says which share of the budget took each.

Screen structures for what the docking tool cannot take. The checks run on your
machine, in a fixed order, and each rejected structure is listed with the first
check it failed. A boron-containing structure, a two-component structure and a
salt are all refused here:

```python
import pandas as pd

from deeporigin.drug_discovery.docking_prescreen import screen_for_docking

structures = pd.DataFrame(
    {
        "structure_key": [
            "CCO",
            "OB(O)c1ccccc1",
            "c1ccccc1.c1ccncc1",
            "[Na+].[Cl-]",
            "CC(=O)Nc1ccc(O)cc1",
        ]
    }
)

screened = screen_for_docking(structures)
assert list(screened.candidates["structure_key"]) == ["CCO", "CC(=O)Nc1ccc(O)cc1"]
assert screened.dropped["detail"].tolist() == [
    "unsupported_element",
    "multiple_fragments",
    "multiple_fragments",
]
screened.dropped[["smiles", "reason", "detail"]]
```

Plan how a list of ligands is split into docking executions. The shards keep the
order of the ligands, are as even as possible, and none is larger than the shard
size:

```python
from deeporigin.drug_discovery.sharded_docking import plan_shards

ligand_ids = [f"ligand-{i}" for i in range(1200)]
shards = plan_shards(ligand_ids, 500)
assert [len(shard) for shard in shards] == [400, 400, 400]
```

The lazy export of the workflow class resolves like any other class of the
package:

```python
from deeporigin.drug_discovery import CandidateWorkflow

assert CandidateWorkflow.__name__ == "CandidateWorkflow"
```

The platform-facing helpers take a client and run against your project:
`register_ligands` (registers candidates as ligands, never trusting the order of
the answer), `find_ligands` (the read-only look-up), `dock_in_shards` (quote
first, confirm within a cap, read back by ligand), `read_scores` and
`CostLedger`. See the [helpers reference](../ref/candidate_helpers.md).

## Limits

- **Enumeration sites** are the hit's non-hydrogen substituents relative to the
  core: each group of atoms outside the core that touches it is one site, in the
  hit as written. A position where the core carries only a hydrogen is not a
  site.
- **The enumerator service handles one request at a time**, so sites are
  enumerated one after the other (`EnumerationSettings.max_parallel_sites`).
  When sites do run together, the first error ends the wait without waiting for
  the sites that are still running, a platform restriction is raised ahead of
  any other error, and the errors that are not raised are logged.
- **Ligand registration creates project ligands for every candidate**, up to
  `budget`. The SDK cannot read how many more ligands your project may take.
  Check that yourself and set `RunLimits.ligand_headroom`: a run that would
  create more new ligands stops before the first one is written. A structure of
  more than 1,000 characters is not registered: the platform's look-up refuses
  it, so the candidate stays `unresolved`.
- **`budget` is an upper bound.** The local screen runs after the cut and can
  remove a few candidates, which leaves a hole in the budget instead of being
  replaced; the stage counts show it.
- **Extension blocks.** Structures written with a SMILES extension block, for
  example enhanced stereo, are dropped and counted (`unsupported_notation`).
- **What a quote means.** The SDK checks the platform's quotes against
  `max_cost`. It has no other source for what a run will be charged.

## Third-party library

Searching `onepot` sends the query structure, here the hit, to Onepot, a third
party. It is never selected by default; pass it explicitly to opt in:

```{.python notest}
from deeporigin.drug_discovery.candidate_workflow import SearchSettings

workflow = CandidateWorkflow(
    ...,
    search=SearchSettings(libraries=("enamine_real_synthons", "onepot")),
)
```

It is searched once, whatever `modes` says, because it scores by its own method
and takes neither a fingerprint nor a cutoff; that search is one more execution
beside the one per mode, its rows carry the source `search:onepot`, and its
`limit` is held to 1,000. A `SearchSettings` that asks for more is not refused:
with `onepot` as the only library the workflow is built and that search returns
at most 1,000 hits.

`plan()` lists it in `plan.warnings` when it is included. See
[`LigandSearch`](../ref/ligand_search.md) for what each library does.

See the [API reference](../ref/candidate_workflow.md) for the full signatures.
