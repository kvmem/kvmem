# Bounded KV block repository

The common C++17 `kvmem` target compiles the portable repository, its CPU
reclamation worker and its scoring function. They come from
[`kvmem/kvmem-vllm` at `3e318906f02cbd60477efe2fe9266d442a189154`](https://github.com/kvmem/kvmem-vllm/tree/3e318906f02cbd60477efe2fe9266d442a189154/third_party/qw3)
under the [Apache 2.0 license](LICENSE). The upstream `PROVENANCE.json` traces
that directory to `Di-Chai/qw3` at `1410cfe284726edb4161381546fe3915110331c9`
with local changes.

`import_repository.py` reads the pinned Git objects from a local clone. It moves
the source into namespace `kvmem`, adjusts includes and retains the repository,
the repository GC policy and the portable tests. The policy score and repository
worker bodies are unchanged. The original dense store, its separate GC worker,
the optional POSIX NVMe cleanup helper and tests requiring them are excluded.
One test uses an unsigned zero to match the flags type.

From this directory, verify the three public headers in `../../include/kvmem`,
the sources, tests and license against the pinned commit with
`python3 import_repository.py /path/to/kvmem-vllm`. Use `--write` to regenerate
these files. No upstream checkout or Python interpreter is needed at build time.

## Integration

Include `kvmem/kvmem_repository_gc.hpp` and link `kvmem`. The caller owns the
payload storage and all device operations. Creating a repository alone starts
no worker.

* Use one append producer per `KvMemRepository`. Keep `KvMemBlockHandle`
  (slot and generation) with its repository identity. An empty
  `try_reserve(begin, count)` means admission must wait for capacity.
* Give each asynchronous writer a `Reservation::lease()` before dispatch.
  Use `commit()` to make the record visible when the payload is ready, or
  `cancel()` to discard it. Readers acquire `try_pin(handle)`. Move or clone
  a lease per consumer and release it only after its actual transfer completes.
* Use one reclaimer. A `KvMemRepositoryGc` with `background = true` runs it
  on a CPU thread. Configure nonzero ready watermarks within capacity.
  `Mode::Off` still reclaims cancelled or explicitly retired slots.
  For policy eviction, publish backing and protection flags under a live
  lease and advance the history and step counters. Call `notify_progress()`
  after releasing pins to wake the worker.
* The release callback runs on the reclaimer. It must be nonblocking,
  idempotent for this generation, and return true only when the entire
  payload bundle can be reused. A false return retries later. Stop and join
  the worker before destroying the callback's storage.

Run the corresponding CTest targets `kvmem_repository_test`,
`kvmem_repository_gc_test` and `kvmem_gc_test`. These cover the host
lifetime and policy contracts independently of any backend scheduler.

## Asynchronous capture

The optional [CUDA adapter](../../include/kvmem/detail/cuda_transfer.hpp) reuses the
entry, transfer, consumer and host fences from the selector path in
`csrc/restore_pack.cu` at the same revision. The verifier checks their order
around a callback that supplies native, possibly multi-plane copies. The
adapter caches events for the lifetime of a slot, replaces the PyTorch device
guard with the calling engine's device context, and waits on the host only for
restore. The caller must use the same device for all submissions to a pool.

The D2H path follows `src/vllm_kvmem/core/transfer.py::PackedDownloads`
and the accepted-prefix publication rules in `serving/capture_runtime.py`.
[MemorySession::Capture](../../include/kvmem/memory_contract.hpp) uses an
engine-owned queue shared across requests. Each request drains or cancels
its own work. A short-lived working-set transaction does not own the queue.
[NativeKvArchive::Writer](../../include/kvmem/native_kv_payload.hpp) uses
the same queue contract to reserve quota, split spans across leased slots
and scatter new rows into a private tail. Each backend supplies its native
layout, stable row alignment, versions and copy callback. The callback reads
only the specified logical range and packs it plane by plane. Keep the source
rows and pinned allocation alive through the fence. A slot is reusable only
after the worker finishes reading it.

Call `take` at an archive read barrier with the confirmed frontier and versions.
Flush an incomplete compressed index group only when the following forward
cannot overwrite the source. Use `discard` before ordinary fallback to surface
worker failures. Use `reset` when cancelling a branch and before recycling its
addresses. The portable host library does not link CUDA or Python.

`ExecutionView::plan_restore` follows the full-page hits of
`src/vllm_kvmem/serving/restore_reuse.py::layer_plan`. A backend can use the
native moves only if it can preserve the bytes of both K and V after a change
of physical position. Backends with position-dependent K must apply their own
rotation or restore those rows. The current PolyStrata adapter uses spare
generation rows for bounded cold-page uploads. The test
[compare_vllm_capture.py](../../tests/compare_vllm_capture.py) compares
publication, means, sealed bytes and V reuse with the upstream fixtures.
