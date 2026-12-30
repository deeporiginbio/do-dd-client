# `deeporigin.drug_discovery.execution`

Base class for jobs-centric execution objects (`Docking`, `ABFE`, etc.).

Use :meth:`Execution.sync` to refresh any instance that already has an
execution id (including sync-only tools and objects built from ``from_dto``).

## Quote mode (sync vs async)

!!! warning "`quote=True` asks the platform to quote; it does not guarantee nothing runs"
    `quote=True` creates an execution with `approveAmount=-1` and the platform
    decides what that means. A billed tool parks as `Quoted` and runs only after
    `confirm()`. A tool that is not billed (its manifest billing code is
    `__SKIP`, e.g. secondary pharma, molprops, metabolism, protonation) has
    nothing to price and **starts straight away**, whatever `approve_amount` is.
    Check `status` after the call; it is `Quoted` only when nothing is running.

``quote=True`` / ``start(quote=True)`` creates a tools execution with
``approveAmount=-1`` (forces ``Quoted`` on a billed tool; ``0`` would still
auto-confirm free quotes). The
payload is built by :meth:`Execution._make_payload` and must match the
path you will use after :meth:`Execution.confirm`:

- ``quote(mode="async")`` — same shape as a later async :meth:`~deeporigin.drug_discovery.execution_mixins.AsyncExecutableMixin.start` (after confirm).
- ``quote(mode="sync")`` — same shape as a blocking :meth:`~deeporigin.drug_discovery.execution_mixins.SyncExecutableMixin.run`.

``confirm()`` only sends ``executionId`` to the platform; it cannot change inputs
or switch sync/async. The SDK applies the confirm response with
:meth:`Execution.update_from_dto` (``status``, :attr:`~deeporigin.drug_discovery.execution.Execution.cost`,
:attr:`~deeporigin.drug_discovery.execution.Execution.dto`, :attr:`~deeporigin.drug_discovery.execution.Execution.estimate`).
Pricing is derived from ``quotationResult.successfulQuotations`` via
:meth:`Execution._quotation_total` (summed across all billable items).
User log rows from :meth:`Execution.get_user_logs` are formatted via
:meth:`Execution._user_logs_dataframe`. The SDK stores ``_quoted_mode`` so ``start()`` rejects a
sync-mode quote and ``run()`` can reject an async-mode quote (see each tool).

::: src.drug_discovery.execution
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
