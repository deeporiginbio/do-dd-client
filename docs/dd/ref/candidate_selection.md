# Candidate selection

`deeporigin.drug_discovery.candidate_selection` narrows a large pool of
compounds down to a fixed-size batch. It runs entirely on your machine with
[pandas :octicons-link-external-16:](https://pandas.pydata.org/) and
[RDKit :octicons-link-external-16:](https://www.rdkit.org/): there is no
authentication step, no call blocks on a remote job, and every step that works on
a pool takes and returns a `pandas.DataFrame`.

The module is imported from its own path, not from `deeporigin.drug_discovery`:

```python
from deeporigin.drug_discovery.candidate_selection import (
    PropertyFilter,
    deduplicate,
    filter_by_properties,
    merge_candidates,
    select_batch,
)
```

!!! tip "Notebook"
    The `docs/notebooks/clean/candidate-selection.ipynb` notebook runs these
    steps on a small table.

## What you provide and what you get back

You provide one `DataFrame` per source of compounds. Each needs a column of
structures written as simplified molecular-input line-entry system (SMILES)
strings, named `smiles` unless you say otherwise. Any other columns, such as a
score or computed properties, are carried through untouched.

| Step | Call | Returns |
| --- | --- | --- |
| Combine sources | `merge_candidates({"name": df, ...})` | One `DataFrame` with a `source` column |
| Collapse repeats | `deduplicate(pool)` | One row per distinct compound, plus `structure_key`, `duplicate_count` and `sources` columns |
| Apply property windows | `filter_by_properties(pool, [PropertyFilter(...)], on_missing=...)` | The rows that pass |
| Cut to a budget | `select_batch(pool, budget)` | The chosen rows, plus a `selected_by` column |

Each step is independent: use only the ones you need.

## A worked example

```python
import pandas as pd

from deeporigin.drug_discovery.candidate_selection import (
    PropertyFilter,
    deduplicate,
    filter_by_properties,
    merge_candidates,
    select_batch,
)

search = pd.DataFrame(
    {
        "smiles": ["CCN.Cl", "CCCN", "CCCCN", "NCCO", "NC1CC1", "NC1CCCCC1"],
        "score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        "molecular_weight": [45.1, 59.1, 73.1, 61.1, 57.1, 99.2],
    }
)
generated = pd.DataFrame(
    {
        "smiles": ["CCN", "NCc1ccccc1", "C1CCNCC1"],
        "score": [0.3, 0.95, 0.2],
        "molecular_weight": [45.1, 107.2, 85.1],
    }
)

# 1. Combine the sources, then collapse repeats. The hydrochloride "CCN.Cl" and
#    the free base "CCN" are the same compound, so they become one row.
pool = merge_candidates({"search": search, "generated": generated})
pool = deduplicate(pool, score_column="score")

# 2. Keep compounds within a property window. `on_missing` has no default: say
#    whether a compound with no value counts as a failure ("drop"), is ignored
#    ("keep") or raises an error ("error").
pool = filter_by_properties(
    pool,
    [PropertyFilter("molecular_weight", minimum=40, maximum=110)],
    on_missing="drop",
)

# 3. Cut to a budget. Diversity is measured on `structure_key`, the normalized
#    structure that `deduplicate` adds, so salts do not affect the spread.
batch = select_batch(
    pool,
    budget=4,
    score_column="score",
    smiles_column="structure_key",
    seed=0,
)
assert len(batch) == 4
assert "selected_by" in batch.columns
```

## Matching the structure column across sources

Every source has to name its structure column the same way. The frame from
`LigandSet.to_dataframe()` calls it `SMILES`, uppercase, while this module
expects `smiles`, so rename it before merging. Passing `smiles_column` to
`merge_candidates` checks this up front and names the source that disagrees,
instead of letting its rows be left out later:

```python
import pandas as pd

from deeporigin.drug_discovery.candidate_selection import merge_candidates

own = pd.DataFrame({"id": ["a", "b"], "SMILES": ["CCO", "CCN"]})
hits = pd.DataFrame({"smiles": ["CCCC", "CCCl"], "score": [0.9, 0.8]})

own = own.rename(columns={"SMILES": "smiles"})
pool = merge_candidates({"own": own, "search": hits}, smiles_column="smiles")
assert len(pool) == 4
```

A source with no rows can be merged as it is, also with `smiles_column`. A
header-only frame, such as an empty search result read back from a CSV, adds its
column names but does not change the type of any column; the frame of an empty
`LigandSet` has no columns, so it adds nothing. A column with no values at all in
one source is treated the same way, so a source without scores does not turn a
numeric `score` into text.

## How a budget is split

`select_batch` divides the budget between three strategies, by default 50%
best score, 30% structural diversity and 20% coverage of the groups named in
`group_column`. Change the split with `shares`, for example
`shares={"score": 1.0}` together with `score_column` to take the best scores
only. `selected_by` records which strategy took each row.

A strategy only runs if it has what it needs: score needs `score_column` and
coverage needs `group_column`, and either takes only the rows that have a value
there. A share that cannot be filled is not lost, nor is it refused: it is
handed on to the other strategies in turn, so `shares={"score": 1.0}` without a
score column returns a batch picked for diversity, labelled as such in
`selected_by`. A pool no larger than the budget is returned whole.

Structural diversity uses the
[MaxMin picker :octicons-link-external-16:](https://www.rdkit.org/docs/GettingStartedInPython.html#picking-diverse-molecules-using-fingerprints)
on
[Morgan fingerprints :octicons-link-external-16:](https://www.rdkit.org/docs/GettingStartedInPython.html#morgan-fingerprints-circular-fingerprints).
It favours outliers, so filter the pool for drug-likeness first.

## Things to know

- **Diversity is measured on the structure as written.** After `deduplicate`,
  pass `smiles_column="structure_key"` to `select_batch` and `pick_diverse`;
  otherwise a counter-ion changes which compounds look alike.
- **Column labels you name must be unique.** A frame with two columns of the same
  name, for example after joining two result frames side by side, is rejected
  with the label named. `filter_by_properties(reason_column=...)` likewise
  refuses a name that is already a column instead of overwriting it.
  `deduplicate` applies the same rule to the source, `structure_key`,
  `duplicate_count` and `sources` columns, and a `source` column holding anything
  other than names or nulls is a `TypeError` rather than a lost record of where a
  compound came from. `structure_key` is always recomputed: a pool that arrived
  with a column of that name, such as one built from ligand records, is
  overwritten with the normalized structure and a warning counts the rows whose
  value changed, so rename the column first if you need to keep it.
- **Repeatable.** The same pool and `seed` give the same batch, whatever the row
  order or index, as long as no structure appears twice as the same string:
  rows written identically are interchangeable to the picker and fall back to
  row position, so `deduplicate` first when they differ in other columns.
  `seed` must be between 0 and 2\*\*31 - 1. With a `score_column`
  the best-scoring compound is always the first diversity pick, so the seed then
  has no effect and cannot be used to ask for an alternative batch; it only
  varies the result when no score anchors the pick.
- **A score column must be numeric.** A column with values but none of them
  numeric is rejected with a `TypeError`, and a warning counts values that are
  not numeric or a column with no values at all, since the score would
  otherwise rank nothing without saying so.
- **Normalization ignores atom-map numbers** (`[CH3:1]`), so one compound mapped
  two ways is one compound. Dummy atoms (`*`, `[*:1]`) are not checked and keep
  their attachment-point numbers; filter them out first if the pool must hold
  only complete compounds.
- **Rows with no usable structure are left out with a warning** that counts them:
  a missing, empty or unparsable value, one with more than `CANDIDATE_MAX_ATOMS`
  atoms (500), or one whose SMILES text is longer than `CANDIDATE_MAX_SMILES_CHARS`
  (5,000 characters, not counting a CX extension). `deduplicate` also leaves out a
  structure that parses but fails normalization and, unless `require_carbon=False`,
  one with no carbon atom, such as `[Na+]` or water; `select_batch` and
  `pick_diverse` only need a structure to parse.
- **A property window is inclusive unless you ask for a strict bound.**
  `PropertyFilter("logp", maximum=5)` keeps a compound whose logP is exactly 5;
  write `PropertyFilter("logp", exclusive_maximum=5)` for `logp < 5`, and
  `exclusive_minimum` for `>`. One side cannot be given both ways. A bound is
  compared in the precision of the column it is applied to, so a `float32`
  column keeps the rows written exactly on either bound, and a column of whole
  numbers is compared exactly however large the numbers are; a nullable or
  arrow-backed column is read at its own width like any other. Two kinds of
  column fall back to `float64`, where values above 2**53 compare
  approximately: a column of whole numbers that also has a missing value, and
  a column that pandas leaves as objects, such as whole numbers beyond what 64
  bits can hold. Timestamps
  and durations are not property values: a column of them is a `TypeError`
  rather than a window on nanoseconds.
- **A missing value under `on_missing="drop"` is one failure.** It is counted
  like a value outside its window, so `max_failures` can absorb it: with
  `max_failures=1` a compound missing one value is kept if every other window
  passes. Leave `max_failures` at 0 to drop every compound with a missing value.
- **Invalid `shares` are rejected immediately**, whatever the size of the pool or
  budget.
- **A similarity search returns its own query.** When the library holds the query
  compound, it comes back as a hit with the best score, so it takes the first pick
  of the score share. After `deduplicate`, leave it out with
  `pool = pool[pool["structure_key"] != normalize_structure(query_smiles)]`, where
  `normalize_structure` comes from this module. It applies the same normalization
  as `deduplicate` (pass it the same options), so a query written as a salt or in
  another spelling still matches.
- **Property columns must be named the same way in every source.** A row from a
  source that lacks a filtered column has no value for it, so
  `on_missing="drop"` removes it. Rename the columns to match before merging.

## API reference

::: src.drug_discovery.candidate_selection
    options:
      docstring_style: google
      show_root_heading: false
      show_category_heading: true
      show_object_full_path: false
      show_root_toc_entry: false
      inherited_members: true
      members_order: alphabetical
      filters:
        - "!^_"  # Exclude private members (names starting with "_")
      show_signature: true
      show_signature_annotations: true
      show_if_no_docstring: true
      group_by_category: true
