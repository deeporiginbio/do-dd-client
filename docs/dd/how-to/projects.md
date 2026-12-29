# Projects

Use the high-level `deeporigin.projects` module to list and select data platform
projects, inspect ligands, proteins, and executions for the current project, and
sync structures with project scope.

Requires the **core** optional dependency (includes `pandas`) for DataFrame helpers.

## Configuration

The active project is whatever
`DeepOriginClient().project_id` holds in memory.

When `DO_AUTH_TOKEN`, `DO_ORG_KEY`, and `DO_BASE_URL` are all set, the no-arg
`DeepOriginClient()` resolves via environment variables and optional `DO_PROJECT_ID`.
Otherwise the client is built from disk (`from_disk`) with `project_id` unset until
you call `projects.load(...)` or `projects.create(...)`, which select a project
for that process (again, no disk write).

## Switching projects

Only `projects.load(...)` and `projects.create(...)` switch from one selected
project to another, and every change is logged. Anything else that needs a
different project raises, so work never moves without you asking. With no project
selected, restoring a run with `from_id` or `from_dto` selects that run's project.
`list()` selects none.

## What is refused across projects

Writing and running never cross projects on their own:

- Syncing, uploading, updating or registering an object, and running a tool on
  it, raise if the object belongs to a project other than the client's. With no
  project selected they raise for any object that already has a project.
- Confirming a run raises unless the client is on the run's project. A run with
  no project cannot be confirmed.
- `duplicate()` keeps a job in its project. To run elsewhere, build a new job
  from inputs in that project.
- Cancelling a run is always allowed.

Switch with `projects.load(...)`, or pass a client bound to the other project
for that one task. Calls that take plain ids or paths are not checked.

## Working in a second project

Switching is the normal way to work elsewhere. Use a second client only for a
specific task, such as comparing against a run in another project.

To read or compare a run from another project without switching, pass a client
bound to that project:

```{.python notest}
from deeporigin.drug_discovery.protein_prep import ProteinPrep
from deeporigin.platform.client import DeepOriginClient

client = DeepOriginClient()
other = client.for_project("other-project-id")

run = ProteinPrep.from_id("run-id", client=other)
protein = run.get_results()  # read from the other project
```

`client` stays on its own project. Objects returned through `other` use it for
reads. To run or save anything with them, pass `client=other`; without it the call
is refused.

Services that handle several projects should give each caller a bound client,
either `client.for_project(...)` or `DeepOriginClient(..., project_id=...)`.

## API reference

::: deeporigin.projects
    options:
      heading_level: 2
      docstring_style: google
      show_root_heading: true
      show_category_heading: true
      show_object_full_path: false
      show_root_toc_entry: false
      inherited_members: false
      members_order: alphabetical
      filters:
        - "!^_"
      show_signature: true
      show_signature_annotations: true
      show_if_no_docstring: true
      group_by_category: true

## Platform client

Lower-level access uses `deeporigin.platform.projects.Projects` on
`~deeporigin.platform.client.DeepOriginClient` — see `docs/platform/ref/projects.md`.
