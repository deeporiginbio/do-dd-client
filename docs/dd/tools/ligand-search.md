# Ligand Search

Find purchasable analogues of a query molecule in large compound libraries on
the Deep Origin platform.

To run a search you need:

- a query [`Ligand`](../ref/ligand.md) with a SMILES string
- optionally, the libraries to search, the similarity method and its cutoff

Create a `LigandSearch`, call `run()`, and get a `pandas.DataFrame` of hits
back. `run()` blocks until the search finishes, so you must be
[authenticated](../../how-to/auth.md) before calling it.

```{.python notest}
from deeporigin.drug_discovery import Ligand, LigandSearch

query = Ligand.from_smiles("CC(=O)Nc1ccc(O)cc1")

search = LigandSearch(query=query, limit=500)
hits = search.run()
hits.head()
```

## Libraries

Each library has one way to be searched, so there is no search-mode input:

| `libraries` entry | How it is searched | Scored by | Where it runs |
| --- | --- | --- | --- |
| `enamine_real_synthons` | Combinatorial space, searched by similarity to the query | `fingerprint`, kept at or above `threshold` | Deep Origin |
| `onepot` | The provider's own similarity search | its own method; `fingerprint` and `threshold` do not apply | a third party |

Only `enamine_real_synthons` is searched by default. Selecting both searches
each in one execution and ranks all hits together by score, best first,
whichever library they came from. `limit` is applied once, after that merge, so
one library can fill it.

!!! warning "`onepot` sends the query structure outside Deep Origin"
    `onepot` is served by a third party, which receives the query SMILES. It is
    never selected for you: pass it explicitly to opt in, and the SDK emits a
    warning when a submission selects it (Python shows an identical warning
    once per call site by default). `search.sends_query_to_third_party` reports
    whether a given search is affected.

```{.python notest}
hits = LigandSearch(
    query=query,
    libraries=["enamine_real_synthons", "onepot"],
).run()
```

## Similarity method and cutoff

`fingerprint` picks how `enamine_real_synthons` hits are scored:

| `fingerprint` | Score | Note |
| --- | --- | --- |
| `MCS` (default) | Maximum-common-substructure atom Tanimoto | reported as a certified lower bound, so the true similarity is at least the score |
| `ECFP4` | Morgan radius-2 fingerprint Tanimoto on the assembled product | exact |

`threshold` (0 to 1, default 0.4) is the lowest score a
`enamine_real_synthons` hit may have. It is not applied to `onepot` hits,
because that library scores on its own scale. The two scales are not
comparable, so a cutoff that works for one method is not a cutoff for the
other.

## How many hits you get

`limit` is the maximum number of hits returned, applied once after every
selected library is merged and ranked. A search that covers only `onepot` is
held to a lower ceiling of 1,000.

A `limit` above 1,000 needs ligand-search 3.1.0 or newer registered on the
environment you run against; an environment still on an older release refuses
it, and the SDK says so when that happens.

The ceiling is what the tool accepts, not a promise about how long such a
search takes. A limit in the tens of thousands takes proportionally longer and
can outlast the default `run()` timeout, so submit a large search with
`start()` and collect it with `wait()`.

After results are read, `search.row_count` is the number of rows and
`search.cap_hit` says whether the tool reported the list as cut short: it is
`True` when the libraries returned more hits than `limit` and the surplus was
dropped, or when `onepot` returned more than the 1,000 hits it can contribute
to one search (then `row_count` can be well below `limit`). Exactly `limit` hits
with nothing left over leaves it `False`. A `cap_hit` of `False` does not prove
the search was exhaustive, and a count below `limit` is not proof that no
further matches exist.

## Long searches

A search over `enamine_real_synthons` runs as a queued job that can take a few
minutes. `run()` waits for it (up to its `timeout`, 900 seconds by default). For
a longer search, submit it and collect it later:

```{.python notest}
search = LigandSearch(query=query, fingerprint="ECFP4", threshold=0.5)
search.start()
search.wait()
hits = search.get_results()
```

In a notebook, `await search.watch(blocking=True)` can replace `search.wait()`.
`watch` is a coroutine, so calling it without `await` does not wait for
anything.

If `run()` runs out of time it raises, and the search keeps going: call
`wait()` and then `get_results()` on the same instance. Calling `run()` again
while a search is still going is refused rather than submitting a second one —
use `duplicate()` if you really want another search with the same settings.

## Results

`get_results()` downloads the results CSV the tool wrote and parses it. The
columns are, in order:

| Column | What it holds |
| --- | --- |
| `row_id` | position in the ranked list |
| `smiles`, `inchikey` | the hit structure |
| `library` | which library the hit came from |
| `vendor_name`, `vendor_catalog_id`, `vendor_url` | supplier details, where the library has them |
| `price_usd`, `supplier_risk` | catalog price, for catalog hits only |
| `result_type` | `catalog` for a catalog entry, `reconstructed` for an assembled product |
| `reaction_rules` | rules used to assemble a reconstructed product |
| `score`, `score_is_lower_bound`, `match_size` | similarity to the query |
| `vendor_molecular_weight`, `vendor_logp`, `vendor_tpsa`, `hbd`, `hba`, `rotatable_bonds`, `heavy_atoms` | descriptors, where the library reports them |

Not every column is filled in for every library. To keep the raw file instead of
parsing it, use `download_results()`:

```{.python notest}
search.download_results("hits.csv")
```

## Existing executions

Reconstruct a `LigandSearch` from an existing tools execution ID (for example to
re-fetch results in a later session):

```{.python notest}
search = LigandSearch.from_id("<executionId>")
hits = search.get_results()
```

`LigandSearch.from_last_run()` does the same for the most recent search, and
`LigandSearch.list()` lists stored searches. A stored execution whose query
cannot be read back is rehydrated with `query` set to `None` rather than
refused, so one odd record never breaks a listing.

See the [API reference](../ref/ligand_search.md) for the full signature.
