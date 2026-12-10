# tomojax.backends

`tomojax.backends` handles device memory probes and resolved subprocess calls.

## Public API

From `tomojax.backends`:

- `device_free_memory_bytes(*, device=None)`
- `run_resolved_command(...)`
- `check_output_resolved_command(...)`

From `tomojax.backends.api` (expert helpers, alongside the exports above):

- `is_oom_error(exc)`

## Invariants

- Public imports go through `tomojax.backends` or `tomojax.backends.api`, not
  private `_memory` or `_subprocesses`.
- Subprocess probes resolve executables and run with `shell=False`.
