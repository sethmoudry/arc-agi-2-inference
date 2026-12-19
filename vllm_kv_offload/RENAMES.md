# Portable path mapping

| Original source | Portable path |
|---|---|
| exp524 v6 tests/exact_source | src/base/ |
| exp524 v6 vendor/exp515: base port plus packed delta | src/01_rebased_port.patch |
| exp524 v6 vendor/reload_fix | src/02_reload_stride.patch |
| exp524 v6 vendor/capacity_fix | src/03_host_capacity.patch |
| Output after those three original installers | src/final/ |
| exp502 offload_port custom helper source | src/context/ |
| exp524 v6 offload_boot.py install_native sequence | src/install.py, new portable adapter |
| exp524 v6 memory_guard.py sizing policy | INTEGRATION.md host cache rule; no stop callback copied |
| exp515 no-MTP checkpoint regression | tests/test_checkpoint.py |
| exp515 reply snapshot default regression | tests/test_snapshot_default.py |
| exp515 mutable-tail regression | tests/test_store_boundary.py |
| exp524 recurrent stride and capacity regression logic | tests/test_layout_and_capacity.py |
| Memory monitor utility (`host_memory_watch.py`) | scripts/host_memory_watch.py, adapted for this package |
| exp524 v6 receipts/p525 | evidence/, small redacted extracts |

Runtime module names and environment names remain unchanged. The existing source
imports them by name. Renaming them would change the tested integration.
The portable installer uses unified patches instead of the original hash-gated
installers. Hashes supply provenance and review information only.
The monitor uses the standard Python library. It omits process names, command
lines, cgroup paths, and file maps from its output.
