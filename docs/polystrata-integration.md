# PolyStrata integration

The integration pins upstream `v0.2.20-poly.15` at
`d729601e0ee36f772df3b39a35c6ef296f0e8745`. The ordered patches in
`backends/versions.json` carry the native KVMem adapter for Qwen35MoE,
Qwen4-35B-A3B (`qwen4exp`), Gemma 4 and Inkling 2 Mini (including unified symmetric auto keep bands,
Tier-2 `attend_batch()` logical `page_starts` prefill for CUDA/HIP, WDDM-aware
`Gemma4::twin_cover()`, spill-only chunked D2H with in-place GPU D2D compaction,
Inkling 2 Mini vision and default sampling, RO15 linear read-only GDN/PLE verify under KVMem with
multi-branch tree verify and burst-window speculative paths disabled under KVMem, opt-in CUDA Layerwise
recall, fast-solo/fast-batch/batch-MTP Qwen4 paths, and the corresponding Terminal
frontend with multimodal `GeneratedHistory`). Prepare the source with
`scripts/prepare-backends.py --backend polystrata` and configure
`backends/polystrata/engine`. Source launches locate the frontend in
`backends/polystrata/terminal`. The Windows packager supplies the standalone
frontend layout used by existing packaged launchers.

Under `v0.2.20-poly.15` on CUDA, Qwen4 retains resident `DenseTc` prompt scratch by default
(`STRATA_POLY_DENSE_TC_KEEP=1`) and enables wide masked-MMA MMVQ (`STRATA_POLY_WIDE_MMA=1`),
in-place Q8_0 planar repacking (`STRATA_POLY_Q8_PLANES=1`), and linear RO15 read-only verify
(`STRATA_POLY_GDN_RO_VERIFY=1`). Strict byte-exact `window(4) == serial eval(1)` parity checks
(such as `poly_kvmem_mtp_test`) should set `STRATA_POLY_WIDE_MMA=0` to avoid expected 1-LSB
Tensor Core MMA vs scalar MMVQ rounding differences. On Windows KVMem builds, CPU worker threads
preserve the `KVMEM_POLY_SPINS` (default 8,000 iterations) short spin policy rather than upstream's
2,500 us busy-spin default to avoid contention with Qwen4's 32-thread PLE gather pool; set
`STRATA_POLY_CPU_SPIN_US=N` (>0) explicitly to opt in to microsecond spinning. On Windows managed
KVMem launches, Qwen4 uses a hybrid PLE path by default: long-context prefill keeps upstream's
memory-mapped 32-thread gather while small decode windows (`<= 16` rows, including solo AR/DMTP and
batched decode) read PLE rows through `DirectIoReader` (`FILE_FLAG_RANDOM_ACCESS`) with inline
dequantization and DMTP prefix prefetch, avoiding mmap readahead amplification without sacrificing
prefill throughput (set `KVMEM_POLY_QWEN4_BUFFERED_PLE=0` to disable, or pass `--ple-direct` /
`STRATA_PLE_DIRECT=auto` to also use the unbuffered direct row cache for prefill).

Qwen35MoE and Qwen4-35B-A3B (`qwen4exp`) use F16 or Q8_0 for KVMem. Gemma 4 uses F16, int8 or int8k.
Inkling 2 Mini (`inkling2_loop` and Unsloth `inkling2`) supports FP16, Q8_0
and FP8 E4M3 KV for KVMem on Windows CUDA, and FP16 and Q8_0 KV on AMD HIP.
KVMem owns those models' compact cache and state boundaries. Upstream
`--kv-resident` uses its own host-backed cache.

For Legacy managed KV on one GPU with virtual memory management (VMM) and
resizable expert placement, PolyStrata maps KV pages on demand by default.
Each sequence can grow to `--kvmem-budget` plus `--kvmem-gen-reserve` rows.
Both values count tokens. The latter also provides space for transfers and
provisional writes. The native allocator can reclaim expert memory as it
maps pages. KVMem controls the compact view and page transfers within that
limit. Physical page rounding, other slots, and auxiliary buffers also use
VRAM.

Use `--kv-whole` or `STRATA_KVMEM_LAZY_KV=0` for eager allocation. Frozen
expert placement, budget planning, and configurations without VMM also use
eager allocation. `KVMEM_LEDGER` reports the initial mapped and reserved
KV bytes across sequences. Set `KVMEM_POLY_STORAGE_METRICS=1` to see
`KVMEM_RESIDENCY` with per-slot row counts and total mapped bytes.

## Automatic expert uploads on CUDA

When stack trimming is active and the expert cache is partial and unfrozen,
the engine measures host-to-device bandwidth at startup. A positive result
below 10 GB/s triggers one more probe. If both results are positive and
below 10 GB/s, the engine allows one expert upload in flight during decode.
Several uploads can still finish during one token.

Otherwise the engine retains the existing scaling rule using the faster valid
measurement. Below 50 GB/s it rounds the model default times the measured
bandwidth divided by 50, with a minimum of eight. At or above 50 GB/s or
if the initial probe fails, it keeps the model default. An explicit
`--expert-swaps N` (including zero) bypasses probing.

## CPU expert waits on Windows CUDA and HIP

On Windows, KVMem uses the same wait policy for NVIDIA CUDA and AMD HIP.
CPU expert workers and the helper running alongside the caller spin for
up to 8,000 iterations between batches before blocking. Both keep normal
thread priority.
The thread count still follows `--threads` and the existing CPU defaults.

Set `KVMEM_POLY_SPINS` before starting the worker to tune this tradeoff.
Use `4000` for shorter waits, `0` to park immediately or `20000` for the
v0.20.poly2 wait policy. The worker reads the value once at startup.
Malformed values and values outside 0–20,000 select the default. Shorter
waits can reduce CPU use at the cost of more wakeups.

## Automatic settings for concurrent Qwen4 requests

The console and `tools/polystrata/server.py` choose worker settings at launch
from the configured concurrency. They keep the existing single-request
defaults, including DMTP selection. At concurrency 2–8, automatic settings
apply to Qwen4 (`qwen4exp` in the GGUF metadata) with CUDA, Q8_0 KV, legacy
recall, RAM-only storage and no external draft model. The number of active
requests can change without reconfiguring the worker.

| Worker environment variable | Enabled automatically for eligible launches |
| --- | --- |
| `KVMEM_ASYNC_CAPTURE` | All |
| `KVMEM_POLY_QWEN4_FAST_BATCH` | Windows |
| `KVMEM_POLY_COMPACT_STEP` | Drafting off, or Windows fast batch enabled |
| `KVMEM_POLY_RETAIN_VIEW` | History reuse with at least one idle session |
| `KVMEM_POLY_DIRECT_SLOTS` | Same history conditions, with drafting off |

Each explicit environment value wins. Set `KVMEM_ASYNC_CAPTURE=0` before
launch to suppress all automatic settings while keeping any individually
specified flags. Set a single flag to `0` to disable just that optimization.
Use `server.py --dry-run` with the same arguments to inspect `env`. Direct
`strata-poly` invocations keep their existing opt-in behavior. The worker
still checks each operation for eligibility. With MTP configured, retained
checkpoints can use direct state staging even when the KV view needs a restore.

## Qwen4 batch MTP (opt-in)

Choosing MTP alone preserves the single-writer behavior. To also speculate
during concurrent decode, select embedded MTP and add `"--batch-mtp"` to
the console's native launch argument array. Keep other arguments in the
array. With `tools/polystrata/server.py`, for example, add
`--concurrency 4 --kv-type q8_0 --mtp-drafts 3 --batch-mtp` to an existing
Qwen4 CUDA command. The worker must advertise `qwen4_batch_mtp`. Direct
worker launches also need `--kvmem-mtp`, `--batch 2` through `--batch 8` and
`--window 2` through `--window 4`. The native `STRATA_BATCH_MTP=1` override
is equivalent to passing the batch flag. Remove both to disable batch MTP.
Use `--mtp-drafts 0` with neither override to disable all MTP in the wrapper.

This path requires one CUDA device, Qwen4 with its own embedded head,
legacy recall, Q8_0 KV and at least two prefill rows per slot. External
draft models and DMTP are unsupported. No active-request threshold changes
the user's choice. The existing solo path can still use its full window.
In a batch each eligible slot proposes at most one token. A slot near a
stop, a hold or a memory limit can verify just its ordinary input.
Only accepted rows advance recurrent state, KV, page statistics and
feedback. Look for `batch_mtp=1` at startup and `draft_n` and
`draft_n_accepted` in HTTP timings. Use `--verify-transfers` in the
wrapper for per-slot `KVMEM_POLY batch_keep` diagnostics.

Windows fast batch can sample a proposal from compact top-k scores and
verify it with the target distribution, including residual sampling on
rejection. This can change the random draws for a fixed seed. Set
`KVMEM_POLY_QWEN4_DRAFT_SAMPLE=0` for greedy proposals. Explicit
`--leviathan` keeps the full-logit verification path. Compare throughput
on your own prompts, especially at high concurrency where verification
and extra state can outweigh the accepted drafts.

## Legacy capture and session reuse

For Qwen4 batched decode on CUDA, a single accepted token per active
sequence can use the existing logits synchronization point for K statistics.
The backend keeps the query rows on the GPU until replay finishes and
samples page feedback outside the graph. Batch MTP stages draft and
target keys separately until acceptance. Query capture stays per sequence.
With dynamic Q8_0 rows and either no draft or batch MTP, KVMem uses the
native cross-layer strides. Set
`KVMEM_ASYNC_CAPTURE=1` for background publication. The bulk worker unpacks
interleaved Q8 rows before publishing CPU records. Its reusable host scratch
holds at most one transfer slice in addition to the pinned staging memory.

Between managed prompt chunks, active slots receive at least one decode
step when there is time to run. The engine uses the mean step duration
in that burst to decide whether another step fits. This can admit later
requests earlier at some cost to the first request's token latency.

For multi-session continuations, enable `--kvmem-history-reuse`, reserve at
least one more session than the number of idle histories to retain, and
provide enough Host space for their checkpoint images and KV records.

- `KVMEM_POLY_DIRECT_SLOTS=1` allows eligible non-speculative BGEN prompts
  to prefill into the destination slot. When resuming at or above the
  selection budget, active writers take one step per prompt piece.
- `KVMEM_POLY_COMPACT_STEP=1` permits Qwen4 CUDA step graph reuse after
  compaction. Slot-specific positions and RoPE turns remain separate.
- `KVMEM_POLY_RETAIN_VIEW=1` can reuse native cross-layer Q8 pages in
  the same idle slot. Enable `KVMEM_ASYNC_CAPTURE=1` and use RAM storage
  with no SSD tier or draft model. The checkpoint, resident pages and KV
  versions must match exactly. A miss uses the ordinary restore path.
  Eligible RAM checkpoints fill an accounted private record directly
  and reuse the engine's pinned buffer when available.

The engine shares two queues for accepted statistics and bulk transfers.
Each request uses [MemorySession::Capture](../kvmem/include/kvmem/memory_contract.hpp)
to publish its accepted prefix in order across working-set changes. Both
inline and background updates call [GraphSnapshot::accept](../kvmem/include/kvmem/graph_recall.hpp)
to advance Mean-K and the attention graph together.
[NativeKvArchive::Writer](../kvmem/include/kvmem/native_kv_payload.hpp)
keeps partially filled records private until the engine confirms the
session, frontier and versions. The adapter supplies layout constraints,
GPU buffers and completion events. An exchange still waits for any required
bytes before publishing the next view.

The shared page scorer packs FP16 operands in batches on x86 hosts with
AVX and F16C when built with GCC or Clang. Other hosts use the same scalar
rounding rules. The host tests check every finite binary16 value and rounding boundaries.

## Layerwise on CUDA Qwen4

The poly.15 integration includes native Layerwise support. The final
`qsa-indexer` patch adds the scoring paths and working-set pins below.
The linked 2026-12-16 GPU comparisons used the earlier poly.13 build.
Legacy remains the default in the worker, launcher and UI. Discovering
Layerwise support leaves the selected strategy unchanged. The profile qualifies
one CUDA device, one active text request, `qwen4exp`, F16 or Q8_0 KV,
32/64-token pages, RAM history and optional embedded MTP. The managed owner
uses original logical RoPE positions and eager execution. Check
`--kvmem-capabilities` on the actual worker. Look for
`recall_strategies.layerwise.current_layer_q=true` and `query_replay=false`.
The launch preview can describe other workers. This profile rejects HIP,
external drafts, DMTP, multiple active sequences, split devices, vision, lazy KV growth
and SSD, including activation spill. Retained histories share one GPU slot.
Layerwise uses fixed KV allocations and synchronous capture. Leave
`STRATA_KVMEM_LAZY_KV` and `KVMEM_ASYNC_CAPTURE` unset or set both to
`0`. Explicitly enabling either option is rejected. The automatic settings
for concurrent Legacy requests do not apply to Layerwise.

For an existing Qwen4 launch, set `RecallStrategy=layerwise` and
`SpeculativeMode=none`. The Python frontend accepts
`--recall-strategy layerwise --draft-method none --concurrency 1 --history-reuse`.
An example of the corresponding native options follows.

```text
--kvmem-recall-strategy layerwise --kv q8_0 --window 1 --no-draft --lookup 0
--kvmem-budget 4096 --kvmem-gen-reserve 2048 --prompt-batch 2048
--kvmem-block-tokens 32 --kvmem-history-reuse --kvmem-sessions 4 --kvmem-host-mib 12288
```

### Embedded Qwen4 MTP with Layerwise

For an adaptive four-token verification window, use the following frontend
options with the same budget and model. This enables up to three draft
tokens alongside the target token. Leave tool-time reselection off.

```text
--recall-strategy layerwise --draft-method mtp --mtp-drafts 3
--layerwise-mtp-history first-layer --history-reuse --concurrency 1
--layerwise-query-scorer qsa_indexer --layerwise-prefill-scorer indexer_raw
--layerwise-indexer-half-life 4096 --layerwise-decode-query-rows 0
```

The worker takes `--window 4 --kvmem-mtp --kvmem-layerwise-mtp-history first-layer`.
Its capability profile must advertise `speculative.mtp` under Layerwise.
The first target layer supplies the page IDs for the embedded draft
layer. That layer moves its own keys, values, scales and index data.
Each target layer still computes its own scores. Output sampling and
thinking state advance only over accepted rows. When a rejected draft
crosses a page boundary, the worker drops its extra column from each
accepted attention row before updating the Layerwise scores.

Set `KVMEM_POLY_DECODE_METRICS=1` to log offered and accepted drafts.
The [QSA tool replay](benchmarks/polystrata-qsa-tool-gap-3090-20261216.md)
supports this window with `--worker-log` and tool-time reselection off.
It checks both the accepted draft count and the first layer's additional
transfer planes. See the [prefill comparison](benchmarks/polystrata-qsa-prefill-decay-3090-20261216.md)
for the separate accuracy and throughput results with ordinary decoding.

Set the context to cover both messages and the desired output. Reserve at
least three pages. The five existing Layerwise resource flags control
Mean-K staging, activation spill (must be zero), native stripe staging,
catalog/retained map metadata and feedback descriptors. Default sizes
are 256/0/16/256/128 MiB respectively. The native KV and model state
archives use the ordinary shared Host quota. Resource limits do not
bound total process RSS, model mappings or all CUDA allocations.

Let H be the Query start rounded down to a physical page, B the history
budget and R the reserve. With H below B, ordinary streaming prefill admits
the initial document. With H at least B, both live and parked prefix
searches stop at H. The worker restores the exact state and sealed KV at
an eligible checkpoint and computes any gap. The evaluation from H
through the last template token must fit one native prompt batch and
leave one page of R. Question pages and sink must leave a rolling page
in B. The worker rejects oversized evaluations before changing owner.
It never clips an explicit interval to the Legacy query limit.

### Single-turn document questions

For a text-only first user turn (optionally preceded by system or developer
messages) longer than B + R, the chat frontend can now select a trailing
task within the user message. This applies to both Layerwise scorers. It
changes only the implicit Query span. The worker still sees every rendered
token at its original position and accumulates prefill feedback on the
document. The resulting `mode=current_q` evaluates the aligned suffix once
and scores only the chosen user rows.

The frontend uses the worker's page size and `max_evaluation_tokens`. The
window includes the template trailer and leaves room for the sink and a
rolling page. Within this window it prefers a task label in the final
paragraph, then a final question line, then the last paragraph. Without
a delimiter it uses the bounded suffix. A token straddling the boundary
belongs to the task. If no user token fits, the original span is preserved.

This heuristic cannot identify every task, particularly a question before
the document. For a known trailing task, a client can still set
`"kvmem_query": {"message": 0, "start": 90000, "end": 90045}` in the request.
The half-open character offsets count Unicode code points inside message 0.
An explicit range takes precedence and follows the usual admission rules.
The native token protocol still takes `query_begin` and `query_end` from its
caller. Multi-turn, tool-result, image and Legacy requests retain their policies.

If a reasoning limit forces the frontend to append generated tokens beyond
the inferred projection window, it sends the next pass as an assistant
continuation without a new Query. The same HTTP request can therefore have
multiple native passes. Without history reuse the continuation recomputes
its prompt, which can affect answer quality.

See the [single-turn Query comparison](benchmarks/polystrata-single-turn-query-3090-20261216.md)
and the [original dense enumeration study](benchmarks/polystrata-layerwise-qwen4-20261215-needles.md)
for the scope and limits of these results.

By default each layer consumes its normalized pre-RoPE Q on the producer
stream. The common page-softmax scorer reads only real question rows.
Each layer gets one independent chronological view. Retained stripes
move on device and only missing K, V, scales and pooled index bytes
are uploaded. The indexer writes current keys after restoration. Native
QSA still selects individual keys for actual attention. Feedback samples
use the same selected IDs, with one distribution per layer and accepted
row. By default a tool continuation has no cold selection. Pressure preserves
accepted question pins and operates only on that layer's resident pages.
Checkpoints retain the maps, pins and pressure snapshots with the same
sealed history and recurrent state. Recovery discards partial GPU moves.

### Optional native QSA scoring and tool results

For the Python server, add the following to the Layerwise launch above.

```text
--layerwise-query-scorer qsa_indexer --layerwise-prefill-scorer indexer_raw
```

For the worker, prefix these options with `--kvmem-` in place of `--`.
Check `recall_strategies.layerwise.qsa_indexer` in the worker capabilities.
The two choices are independent. Omitting them keeps `mean_k` and `attention`.

* `qsa_indexer` uses the last 1,024 real user rows at most, with original
  positions, the model's indexer Q projection and archived pooled index keys.
  Complete public groups compete with history in the causal top-k. Each page
  receives the peak normalized winner mass per row. All visible scores break
  ties, then earlier pages win. Existing sink, recent and pinned pages still
  take priority. The full evaluation and its batch limits are unchanged.
* `indexer_raw` uses the native selected groups on accepted, competitive
  prefill rows. Each page accumulates its largest selected raw logit per
  sampled row. Under pressure the pool remains the layer's resident pages.
  A layer without positive evidence can borrow scores from the other layers.
  Output Pressure still uses attention feedback.

For long prompts, `--layerwise-indexer-half-life 4096` opts into an
exponentially weighted mean of the same native `indexer_raw` observations.
The half-life is measured in **accepted original tokens**. A sampled row
at age *t* has weight `2^(-t / half_life)`. The common pressure tracker
decays both the sum and its visible-row weight across batches. A visible
page that wins nothing contributes a zero. Each logical page counts once
per row even when its columns are split. Hidden pages receive no new
observations. Omitting the flag or setting it to zero preserves the vLLM
raw sum. Positive values require `--layerwise-prefill-scorer indexer_raw`.

The separate `--layerwise-pressure-policy vllm` option removes the fixed
recent-page quota during prefill and reserves Query replay space only when
its start fits the current window. The default `keep_tail` keeps the recent
quota and reserves replay space in every prefill window. Neither option
changes the final Query scorer, the decode feedback source or the tool-time
switch. See the [3090 accuracy comparison](benchmarks/polystrata-qsa-prefill-decay-3090-20261216.md)
for the paired inputs and limits of this experiment.

Tool-time reselection is **off by default**, even with both scorers enabled.
Omit `--layerwise-decode-query-rows` or set it to `0` to skip the decode Q
ring and background job. To opt in, use `--history-reuse` and
`--layerwise-query-scorer qsa_indexer --layerwise-decode-query-rows 8`.
The accepted range when enabled is 1 to 512. The worker spelling is
`--kvmem-layerwise-decode-query-rows 8`.

With this option, eligible turns above budget snapshot the last accepted
decode rows and start a background selection before the next role is known.
The worker scores immutable history on a separate CUDA stream. It leaves
the live KV slots untouched. Only a matching tool response without a new
user query can claim the single-use result. The Python frontend derives
`tool_result=1` from the message role. The worker checks the exact prefix,
history versions, layer list, pins and budget before applying the selection.
A tool that returns early may wait for scoring. KV uploads and the resulting
attention changes take effect on resume. Look for `KVMEM_INDEXER`,
`KVMEM_INDEXER_PRESSURE` and `KVMEM_TOOL_GAP` in the native log.
The [Qwen4 replay](benchmarks/polystrata-qsa-tool-gap-3090-20261216.md)
describes the comparison with kvmem-vllm and how to reproduce the checks.

### Recent file reads and edits

The Layerwise gateway can keep recent tool activity in the selected history.
This uses the working-set policy from `kvmem-vllm` at `d7a4bf4c`. All step
windows default to zero. For example, with a 32K history budget, run the
PolyStrata server with these additional arguments.

```sh
--pin-read-steps 20 --pin-reread-steps 40 --pin-edit-steps 20 --pin-cap 8192
```

An assistant turn advances the step counter. The policy prefers edit calls,
then redundant re-reads, then other read results. A re-read matches at least
half of five or more nontrivial lines from earlier output or commands. Reads
that verify a recent edit stay in the ordinary read group. A tool result
becomes eligible after the next assistant turn. Large spans are skipped
whole. Each span is charged in full KV blocks against the cap inside the
history budget. The generation reserve stays unchanged.

The ChatML adapter uses structured tool calls and final prompt coordinates,
including reused generation history. It supports shell commands and native
read, write and edit tools. The worker combines these pages with the user
question, leaves space for rolling appends and applies them to every layer
during Query and Pressure. On resume it can restore newly required pages from
the sealed CPU archive. Empty plans clear expired file pins. Tool-time
selection stays independently opt-in. Check `KVMEM_WORKING_SET` for counts,
`KVMEM_PIN_COVERAGE` for per-layer Query checks and
`KVMEM_LAYER_PRESSURE stage=pin_restore` for repairs on resume.

To exercise both paths on an idle Qwen4 server, use 32K selected tokens,
16K reserved tokens, 32-token blocks, history reuse, the pin options above
and zero decode Query rows. Run on the worker host with access to its log.

```sh
python tools/polystrata/working_set_smoke.py --url http://127.0.0.1:18387 --worker-log /path/to/worker.log
```

The test sends synthetic Chat Completions histories. It checks the answer
and all ten layer maps after a prefill overflow, then sends parallel tool
results and checks archive restoration when the read becomes eligible on
the following turn. It does not execute the example commands.

### Layerwise logs and probes

The native log distinguishes `KVMEM_LAYER_REUSE`, `KVMEM_LAYER_REQUEST`,
`KVMEM_LAYER_Q`, `KVMEM_LAYER_TRANSFER`, `KVMEM_LAYER_ACCEPT` and
`KVMEM_LAYER_PRESSURE`. Use `KVMEM_POLY_LAYER_TRACE=1` for page IDs
and half-open QSA token ranges, `KVMEM_POLY_STORAGE_METRICS=1` for process
transfer counters and `KVMEM_POLY_PROFILE=1` for phase timing. Transfer
verification reads device bytes back and should be disabled for timing.
With an idle local server, no thinking, a fresh worker log and a document
larger than B+R, run the ordinary two-turn check below. It records both
requests, responses and per-turn native logs, including failures.

```sh
python tools/polystrata/layerwise_probe.py --model MODEL.gguf --port 8080 \
  --worker-log worker.log --length 32768 --seed 1391 --distractors --output evidence.json
```

Use `--strategy legacy` on the matched Legacy server, and supply
`--block 64` for a 64-token page configuration. See the
[Qwen4 qualification record](benchmarks/polystrata-layerwise-qwen4-20261215.md)
for the CUDA and host targets, measurements and limits of the comparison.

## Legacy model support

`qwen4exp` under KVMem preserves its QSA sparse indexer (`idx_pool` managed as a
KVMem `RawKey` plane and `idx_raw_ring` saved/restored per checkpoint), GDN and PLE
recurrent state (`qwen4-gdn-ple-f32-v1`), embedded MTP (`blk.40`), and multi-session
batching (`Concurrency > 1`). `--kvmem-budget` rejects incompatible `qwen4exp`
combinations at startup (`--basinkv`, `--kv-resident`, `--kv q4_0`, and external
`--draft-model` / `--dflash2`). Windows AMD HIP console
launching, ADLX telemetry and ROCm packaging are available for compatible
RDNA 3 / RDNA 4 builds; hardware coverage still depends on the compiled `gfx`
targets and local validation.

Qwen4 segmented batch attention sizes each row from its sequence's compact KV
position. The RoPE turn still uses the logical position. A managed slot transfer
moves both target and draft cursors with the accepted state. With
`--kvmem-verify-transfers`, `KVMEM_POLY batch_capture` reports the sequence,
logical and compact positions, nonzero target key layers, key L1 norm and
sampled attention mass for each ordinary decode step. Unsampled rows have
zero mass. Run `python tools/polystrata/test_attention_rows.py --qwen4` in a
C++ developer shell for CPU coverage of the segmented launch, its internal
fallback, the prefix guard and compressed slot transfers.

On Windows CUDA workers with Qwen4 and Q8_0 KVMem,
`KVMEM_POLY_QWEN4_FAST_BATCH=1` enables faster batched decode.
Set it to `0` for the standard path.
The quality preset, expert selection, KV policy and draft settings stay
unchanged. This switch has no effect on single-request DMTP, split
execution or looped models.

For eligible steps the worker reads the same PLE rows through the Windows
file cache and packs only rows with CPU expert work. Whole-step CUDA graph
replay supports ordinary batches even when single-writer MTP is configured.
It keeps the `KVMEM_POLY_COMPACT_STEP` guard after compaction. Graph keys
distinguish the ordered sequence IDs, compact attention buckets, capture
modes and output mode. A failed PLE read uses the normal reader. A failed
step recording runs the step directly.

For positive-temperature sampling with top-k from 1 through 20, no penalties
and no logit bias, the GPU copies the best 20 entries per vocabulary range.
The CPU applies the original sampler to these candidates. Other sampling
settings and non-finite rows retain the normal output path.

With `--kvmem-verify-transfers` the worker checks PLE bytes against the mapped
table and compares candidate IDs and scores with a full CPU top-20 sort.
For device checks build the explicit `poly_qwen4_batch_test` target and run
it with `CUDA_VISIBLE_DEVICES` set to one GPU UUID.

### Qwen4 single-request and small-batch decode

The Windows CUDA worker can shorten managed Qwen4-35B-A3B verification
windows. It keeps the model's template, sampling, number of drafts, verifier,
expert selection and KV policy. Set `KVMEM_POLY_QWEN4_FAST_SOLO=0` before
launch to return to the original single-request path. The default requires
Q8_0 KV, embedded MTP, one writer without batch slots, the 40-layer
2048-wide model with eight active experts out of 256 and one of these profiles.

| Device and reported memory | Draft path |
| --- | --- |
| RTX 5060 Ti, at least 15 GiB | DMTP, window 2 through 8 |
| RTX 5050 Laptop, at least 7 GiB | Embedded MTP alone, window 4 |

On the 5060 Ti profile only, the existing managed fast batch can also
use the same GR and output kernels for 2 to 8 rows. This requires the
same model dimensions, Q8_0 KV, embedded MTP, a capacity of 2 to 8,
and no DMTP. With explicit batch MTP, 9 to 16 verification rows can
use two tiles or wide MMVQ kernels. An explicit `STRATA_POLY_WIDE_MMA`
setting takes precedence. Small Q8_0 output batches below
four rows retain the native projection. The single-request toggle
does not control this path. Use the independent GR and HEAD switches
to return to the original batch kernels. The policy does not expand
admission to the existing batch graph or to expert memory management.

Split execution, loops, external drafts and the mega graph stay on
their original paths. The
`KVMEM_POLY qwen4_features` log line shows the upper bounds resolved at
load. Each operation also checks the actual layout and execution mode.
Use the following switches individually with value `0` to disable features.
A value of `1` still requires a supported build, device and request.

| Environment variable | Scope and fallback |
| --- | --- |
| `KVMEM_POLY_QWEN4_BUFFERED_PLE` | Solo and batch. On a missing or failed buffered reader, fetch all rows with the existing reader. |
| `KVMEM_POLY_QWEN4_PREFETCH_PLE` | Solo DMTP with host embeddings and buffered PLE. Read two known tokens during drafting. Match the actual row IDs before reuse and advance history only in the target pass. |
| `KVMEM_POLY_QWEN4_DEFER_REFILL` | Solo. Keep optional expert growth reserved for four decode ticks per 64 MiB, at most 16 ticks. Ordinary swaps still settle. Pressure, a path change or an error can force an earlier drain. |
| `KVMEM_POLY_QWEN4_TOPK` | Solo and batch. Use the existing sampler on ordered candidates. Copy all logits for unsupported sampling, consumers of full scores and invalid rows. |
| `KVMEM_POLY_QWEN4_PACK` | Solo and batch. Pack CPU expert rows only when both sides support the same doorbell protocol. |
| `KVMEM_POLY_QWEN4_GR` | Solo and qualified batches. Use the native gated residual path outside the Q8_0 layout with four channels and rank 256, or with an explicit GR override. |
| `KVMEM_POLY_QWEN4_HEAD` | Solo and qualified batches. Require aligned Q6_K or Q8_0 and 2 through 8 rows, with at least 4 for a Q8_0 batch. |

For a reduced CUDA build define any of `KVMEM_Q4_NO_TOPK`,
`KVMEM_Q4_NO_PACK`, `KVMEM_Q4_NO_GR`, `KVMEM_Q4_NO_HEAD` and
`KVMEM_Q4_NO_BATCH_GRAPH` consistently across the worker's translation
units to remove the corresponding call sites. In batch mode the candidate
copy still requires an eligible whole-step graph. Direct steps copy all logits.

For verification use `--kvmem-verify-transfers` on the worker or
`--verify-transfers` on the wrapper. Check PLE bytes, top-k IDs and scores,
paired `solo_refill` and `solo_drain` records, and the accepted frontier
after a hold and resume. Run the explicit `poly_qwen4_solo_test` target
on one device to compare GR and output projections against native operations.

### Windows HIP single-request decode (opt-in)

Set `KVMEM_POLY_QWEN4_HIP_SOLO=1` before starting the HIP worker. Leave
the variable unset or set `KVMEM_POLY_QWEN4_FAST_SOLO=0` to use the
original path. The Q8_0 KV, managed Qwen4-35B-A3B geometry and sampling
checks above still apply. Use one writer with no batch slots or disk tier.
The loader accepts wave32 gfx1100/1101/1102 and gfx1200/1201 with at
least 15 GiB for DMTP windows 2 to 8, or 7 GiB for embedded MTP window 4.
The gfx1151 APU in mixed builds stays on the original path.

The HIP profile uses buffered PLE reads, matching DMTP prefix prefetch,
hipCUB Top-K, packed CPU expert rows, Q8_0 gated residuals and Q6_K/Q8_0
output projection. Each operation has its own fallback. For packed rows
use `STRATA_QWEN4_BELL=1` and `STRATA_POLY_BELL_MULTI=1`. The loader
does not enable these switches globally. Candidate copies use a fixed
device buffer independent of the HIP attention scratch arena. AMD expert
memory policy, deferred growth and batch graph admission are unchanged.

Check `KVMEM_POLY qwen4_features` at startup. The explicit device targets
are `poly_qwen4_solo_test` and `poly_qwen4_batch_test`. With the HIP
switches set, `poly_qwen4_solo_replay_test MODEL.gguf [DMTP_DIR]` compares
fixed proposals, seeded samples, accepted KV and checkpoint bytes with
frozen expert slots. Its window time is separate from application throughput.

RX 9070 XT (gfx1201) was tested with IQ3_S and Q4_K_M on Windows. The
other targets remain experimental. A default profile requires separate
hardware validation.

### HIP qualification checklist before changing defaults

- Keep the CPU policy in `qwen4_fast.hpp` and backend availability in
  `qwen4_backend.hpp`. Before admitting a HIP profile, validate the platform
  reader's buffering, short-read fallback and draft stream ordering. Check
  that rejected prefixes and retries leave the n-gram history intact.
- Supply each linked implementation separately. In `qwen4_batch.hpp`
  implement `q4_collect_candidates` with stable ID ties, non-finite fallback
  and the same candidate layout. Port `q4_send_rows` and `q4_receive_rows`
  together and verify host visibility and completion ordering on HIP.
- In `qwen4_solo.hpp` implement `q4_solo_gr` and `q4_solo_head` separately.
  Check the device's wave size, reductions, quantization and stream ordering
  against the native path in direct execution and graph replay.
- Enable only the corresponding `KVMEM_Q4_HAS_TOPK`, `KVMEM_Q4_HAS_PACK`,
  `KVMEM_Q4_HAS_GR` or `KVMEM_Q4_HAS_HEAD` with a matching build target.
  Qualify `KVMEM_Q4_HAS_BATCH_GRAPH` separately. Preserve AMD memory
  restrictions until residency, pressure, cancellation and transfer failure
  have independent device evidence. A kernel capability grants no VRAM policy.
- Compare each fallback, fixed proposals, accepted and rejected rows, KV
  state, and 1/2/4/8 throughput on the same HIP device for IQ3_S and Q4_K_M
  before enabling a device profile. CUDA measurements do not qualify HIP.

Windows CUDA qualification on `v0.2.20-poly.10` (`v0.20.poly1`) verified
Qwen4-35B-A3B (`qwen4exp`) 256K multi-turn ladders and 3-needle recall across
6 GB (simulated on RTX 5050), 8 GB (RTX 5050 Laptop), and 16 GB (RTX 3080 Ti
Laptop), alongside incompatible-flag guards, `F16` `Concurrency=2` isolation,
NVMe SSD tiering, and Qwen3.6 regression; see the
[poly.10 Qwen4 256K report](benchmarks/polystrata-poly10-qwen4-256k-20261205.md)
([JSON](benchmarks/polystrata-poly10-qwen4-256k-20261205.json)). Earlier
`v0.2.20-poly.8` qualification covered Qwen35MoE, Gemma 4 26B-A4B and Inkling 2
Mini across RTX 3080 Ti (CUDA `sm_86`, 16 GB) and AMD RX 7800M (HIP `gfx1101`,
12 GB). External Gemma 4 assistant MTP remains disabled by the KVMem startup
check and health inspection on this revision.

For dSpark on Windows CUDA or HIP, select **MTP** and a matching dSpark GGUF in the
console, or launch the native worker with `--kvmem-mtp --draft-model FILE
--window 4` and the managed launch flags. Use FP16, FP8 (CUDA) or Q8_0 target KV.
The default preset keeps ordinary decoding.

The draft's full-attention layer keeps at most `--kvmem-budget` history rows
and 64 extra rows for temporary writes in each slot. Draft weights and
temporary compute buffers are shared. Each slot keeps its own draft KV and
feature ring in VRAM. `--kvmem-gen-reserve` applies to the target model. Startup rejects a prefill batch larger than the full-attention
draft ring. Position tags keep overwritten draft rows out of attention.
Drafting resumes after a fresh feature row on checkpoint restore. Acceptance
and throughput depend on the workload and expert residency.

## Inkling 2 Mini

Select **PolyStrata · Inkling 2 Mini** with a Mainline_Support (`inkling2_loop`)
or Unsloth (`inkling2`) GGUF. On one Windows CUDA or AMD HIP GPU, FP16/FP8
decoding supports up to eight active requests and 16 retained conversations,
subject to the configured GPU and host-memory budgets and worker capabilities
(`--kv q8_0` runs one active sequence at a time and serializes concurrent
requests). Each active slot advances on its own KV and recurrent state.
Concurrent Inkling skips CUDA Graph replay and advances the slots in turn.
Workers reporting `inkling2_dspark_batch` can draft and verify independently in
each active slot. The Monitor reports draft offers and acceptances per request.
Q8_0 is the default cross-backend preset (supported on CUDA and AMD HIP); FP8
requires an Ampere or newer NVIDIA GPU and Inkling Flash Attention. Use the
model's own tokenizer and template. When the Inkling thinking-token budget
expires, the server closes the thinking block and lets the model continue with
an answer. The final answer omits the internal block delimiters. When a client
omits sampling parameters, the server defaults to `temperature=0.7`,
`top_p=1.0`, `top_k=0` for Inkling 2.

Vision input for Inkling 2 Mini requires a worker reporting
`"inkling2_vision": true` in `--kvmem-capabilities`, a matching Inkling 2 Mini
`mmproj` GGUF, and `strata-vision.exe` (CUDA or CPU) or `strata-vision-hip.exe`
(AMD HIP GPU, with automatic fallback to `strata-vision.exe`). When an image
expands to more embeddings than `--prompt-batch`, `Inkling2::whole()` chunks
the pure-picture embeddings causally in `--prompt-batch` slices while
preserving KVMem history capture and prefix reuse on follow-up turns.

The Mini's 48 execution slots include eight full-attention slots. Each
full-attention slot has its own KVMem plane, including repeated uses of the
same physical layer. Physical KV rows address the compact cache. Original
token positions determine attention bias and query scaling. KVMem saves the
40 sliding-window rings and convolution state together at a logical token
boundary. A full FP16 state is about 164 MiB for this model and counts toward
the RAM quota. Full-attention KV pages can also use the SSD tier.

Functional Inkling 2 Mini vision checks on this pin covered Windows CUDA
(RTX 3080 Ti `sm_86`) and Windows AMD HIP (RX 7800M `gfx1101`) with a matching
Inkling 2 Mini BF16 projector, verifying image OCR, second-turn KVMem prefix
reuse, and >512-token pure-picture causal chunking under both CPU and HIP GPU
vision readers. These are functional checks on individual test hosts, not a
blanket throughput or quality claim across all cards or quantizations.

In the earlier `v0.2.19-poly.1` qualification, a 22K-token retrieval test missed a cold
record at a 512-token resident budget that native full-context inference found.
In a separate test at that
budget, Query restored the page containing the code while leaving the
preceding page that identified the record outside the working set.

## Previous qualification

The results below were recorded on the specified earlier revisions and
settings. In particular, `poly.9` used upstream
`83a7a33272413bf87b8d2742dc557c165e2cb2d2`.

The poly.9 integration sizes each Qwen35 batched attention launch from that
sequence's compact position, including its decode window. Sequence-buffer lookup
uses the allocated KV capacity rather than the logical context length, preventing
overlapping address ranges from selecting another buffer when KVMem bounds KV.

The KVMem Python launcher preserves the pre-poly.9 mapped-expert default by
passing `--ram-experts-mib -1` when no explicit value is supplied. This does not
lock all expert pages in RAM; the operating system still manages the file
mapping. An explicit MiB limit enables the native RAM expert pool; `-2` selects
poly.9's automatic budget. The automatic pool showed variable decode performance
on the RTX 5050 qualification host, so the launcher does not enable it implicitly.
Native CPU thread selection is unchanged by the launcher.
See the [poly.9 qualification record](benchmarks/polystrata-poly9-qualification-20261111.json)
for the fixes, controlled RTX 5050 comparisons, retained failed investigations,
native acceptance coverage and untested hardware paths.

## Gemma 4 26B-A4B

The earlier `gemma4-kvmem` patch established the following Gemma 4 contracts. It covers bounded
Query/replay, resident-only Pressure, native RAM/SSD history, retained sessions,
concurrent ordinary decode, solo assistant MTP and image input. This source
change requires a rebuilt worker; older release binaries do not gain these
capabilities from a console update alone.

Select **PolyStrata · Gemma 4 26B-A4B** in the console. Its initial settings use
F16 KV and ordinary decoding. Gemma also accepts `int8` and `int8k`; `q8_0` is
the Qwen adapter's format. To enable MTP, select the matching independent
`gemma4-assistant` GGUF in **Draft model** and choose a one-to-three-token draft
ceiling. Native batches use ordinary decode. QAT and non-QAT releases need
their own matching assistant and vision projection files.

Direct launch, using the same model's tokenizer and chat template exported
automatically from its GGUF:

```powershell
python tools/polystrata/server.py --source backends/polystrata --worker PATH/strata-poly.exe --model PATH/gemma-4-26B-A4B-it.gguf --gpu GPU-YOUR-UUID --model-alias kvmem-polystrata-gemma4 --context 262144 --budget 32768 --reserve 2048 --prefill 512 --host-mib 16384 --kv-type f16
```

Add `--mtp-drafts 3 --draft-model PATH/mtp-gemma-4-26B-A4B-it-Q8_0.gguf` for
the assistant. Gemma's exported merges are JSON because token pieces can
contain newlines; automatic export and an explicit tokenizer directory both
accept `merges.json`. Images require a matching mmproj and `strata-vision`;
CPU encoding is the validated route in this change.

The five global layers participate in block recall. The 25 local layers keep
their continuous 1024-token rings, saved with native checkpoints. Rotary
positions stay logical when global rows move to compact physical positions.
PageSoftmax and native attention feedback use Gemma's scale of 1. Checkpoints
at image ends and the assistant turn boundary preserve safe prefixes across
Gemma's generated and reconstructed assistant templates. Tool continuation
keeps the ordinary `(0, 0)` no-Query contract.

At this model's geometry, a full-window checkpoint occupies 200 MiB with F16,
106.25 MiB with int8, or 153.125 MiB with int8k, plus 11 KiB when the assistant
hidden state is present. These state images share the configured native RAM
quota with KV records. Request admission includes one required state image
and the KV replacement margin; with SSD, the state and resident staging must
still fit RAM. Optional history marks are reclaimed before allocating their
replacement, and an optional capture may be skipped under pressure. The live
accepted prefix and an in-flight Query rollback image remain valid. A quota
below the required state size is rejected before prompt evaluation. The full F16
global KV is 20 KiB/token; local rings and execution workspaces are additional.
These are layout sizes, not a measurement of total process memory.

Windows CUDA 13.2 / MSVC / sm120a qualification used fixed UD-Q2_K_XL weights
and matching assistant/mmproj. Necessary checks cover native F16/int8/int8k
records, 32/64-token blocks, graphs, sparse Query/replay, parked histories,
two active sequences, forced SSD reads, elastic experts, assistant acceptance
boundaries and cancellation/reset. Separate document/question HTTP requests over a 12,508-token
document reused 12,501 tokens, captured Query `[12511, 12527)` and answered
correctly. The same document and question also passed an unchanged released
PolyStrata worker with KVMem disabled and a fully resident KVMem reference.
A retained-image follow-up reused 252 tokens and repeated the code correctly.
The references are functional checks, not a throughput comparison. GPU choice
and native evidence are recorded with the task's validation artifacts.

Gemma validation selected idle RTX 5050 Laptop or RTX 5060 Ti; the shared Qwen
Q8/MTP regression used RTX 5060 Ti. The two-slot HTTP check
observed two active slots and correct isolated follow-ups with prefix reuse.
No new AMD, SYCL or Linux GPU qualification is claimed. The 256K configuration
probe reused the same 12.5K document; it is not a 256K-document quality test.
The [validation record](benchmarks/polystrata-gemma4-26ba4b-20261102.json)
distinguishes the initial native matrix from the later Host-quota checks.
Model-free benchmark guards preserve failed HTTP turns and bounded server error
bodies, require question-scoped Query/replay evidence, and reject smoke-only or
incomplete measurements from performance summaries.

The [Gemma performance comparison](benchmarks/polystrata-gemma4-performance-20261102.json)
uses three interleaved rounds on one RTX 5060 Ti, F16 KV, graphs, prompt batch 512,
256 output tokens, and all 3840 experts resident. At 4K input the prefill/decode
gap to the fixed native worker fell from 7.1%/4.7% to 4.7%/1.8%; at 12K it fell
from 8.4%/10.9% to 2.9%/2.3%. The change specializes 512-dimension sampled attention
by page and GQA group, and reuses dead attention scratch for pre-RoPE statistics.
The same 4K CUDA diagnostic reduced feedback-kernel time from 65.1 to 16.8 ms.
Sampling, recall and checkpoint guarantees remain the same. Two-turn HTTP checks
retained the correct answer and 12501 cached tokens in both resident and sparse
cases; sparse question latency still includes state restoration and Query replay.

The backend provides bounded Query/replay, resident-only Pressure on tool
continuations, process-shared RAM/SSD history storage, native concurrent sequences,
solo MTP and CPU/GPU vision. Batch execution uses ordinary decode.
See [launch and package instructions](multi-backend.md#polystrata-qwen35moe-接入2026-10-22-源码).

The mainline adaptation preserves independent scorer, graph and LRFU controls.
The console checks the native worker's capability response before launching the
Python frontend; configured replay limits reach the worker without an alias mismatch.
The frontend forwards native scoring confirmation records to its supervising console.
This change includes the existing launcher and monitor integration. The later unified
chat and console shell work is separate.

The poly.4 update retains the seven ordered KVMem patches, including elastic
workspace/KV/expert management, managed MTP and 32/64-token blocks. It includes
upstream's Windows expert-file read-ahead, tiled router product and MMQ half-sum
overflow protection. The new half-sum scratch buffer keeps its full lifetime
while the larger local elastic workspaces shrink and grow. Native test targets
link the new Flint source required by the upstream engine factory; that historical
qualification covered qwen35moe. Current Gemma coverage is described above.

`STRATA_GDN_MMA=1` is upstream's optional CUDA GDN prefill path and stays off by
default. Its snapshot and graph-recording fallbacks are retained. It requires
separate state/replay validation before claiming a speed or quality benefit.
The web chat's send and regenerate paths share the same explicit request
overrides, client-owned reasoning, native timing and incomplete-stream detection.
The poly.5 qualification below is historical; the current pin is in
`backends/versions.json`. The current pin is the poly.9 release. The poly.9
update carries upstream's multi-row step with optional block-token guesses,
the elastic workspace layer and configurable 32/64-token KVMem blocks; the
rebase keeps KVMem's per-sequence capture, Query/replay and expert staging
beside the new batch and elastic paths. It also retains upstream's
`gemma4-kvmem` layer, rebased onto poly.9, so Gemma 4 26B-A4B support is not
dropped by the version bump.
The poly.5 layer had rebased the integration, added HIP KVMem integration,
linked Kolibri sources into model test targets, and preserved the `(0, 0)`
no-Query sentinel when image tokens are expanded. A continuation must not
reinterpret that sentinel as a request to recall old history.

### Direct HIP launch

After building a HIP worker against this checkout's portable KVMem core,
select it explicitly in the Python launcher:

```sh
python3 tools/polystrata/server.py --backend hip --gpu 0 \
  --source backends/polystrata --worker /path/to/strata-poly \
  --model /path/to/model.gguf
```

`--gpu` is the HIP runtime ordinal reported by `strata-device --list-devices`.
This path does not query `nvidia-smi`. CUDA remains the default and requires a
GPU UUID. When a packaged Windows HIP layout (`workers/polystrata/rocm/bin`) is
present beside `strata-poly.exe`, the Python wrapper prepends `rocm/bin` to
`PATH` automatically. With `--vision-worker`, GPU vision (`--vision-device gpu`)
auto-selects sibling `strata-vision-hip` and retains `strata-vision` as
`cpu_exe` fallback; CPU vision (`--vision-device cpu`) prefers sibling
`strata-vision`. Use a vision encoder built for the selected device and a
projector matching the language model; the filename alone does not prove that
their embedding widths match. Direct HIP launches still print the experimental
notice; deployments require inference checks on the intended AMD architecture,
and build success alone is not a correctness or performance claim.

### Windows AMD HIP console launch and packaging

The Windows console and canonical launcher support packaged and source-built
AMD HIP PolyStrata workers alongside NVIDIA CUDA workers:

- `scripts/windows/start-ui.ps1` detects bundled
  `workers/polystrata/rocm/bin/amdhip64_7.dll` and exports `ROCM_PATH`,
  `HIP_PATH` and `PATH` so GPU discovery (`scripts/console_hardware.py --hip-devices`)
  lists available AMD HIP devices automatically.
- `scripts/windows/start-backend.ps1 -Backend polystrata` detects HIP vs CUDA
  workers, rejects mismatched GPU vendors, maps a selected Windows HIP GPU UUID
  to its HIP ordinal, injects ROCm runtime environment variables (from bundled
  `rocm/`, `-RocmPath`, `ROCM_PATH` or `HIP_PATH`), and auto-selects
  `strata-vision-hip.exe` (with `strata-vision.exe` fallback) in GPU vision mode
  or `strata-vision.exe` in CPU vision mode. Source builds without a bundled
  `rocm/` folder can supply **ROCm runtime directory** (`RocmPath`) in the
  console's PolyStrata custom runtime settings so both capability probing and
  launch succeed.
- `scripts/local-console.py` enriches `/props` and `/api/monitor/snapshot` with
  Windows ADLX GPU telemetry for active AMD HIP PolyStrata sessions.
- `scripts/windows/package-polystrata.ps1 -Backend hip` packages `strata-poly.exe`
  with optional `-VisionWorker` (`strata-vision.exe`) and `-VisionHipWorker`
  (`strata-vision-hip.exe`), copying the transitive ROCm DLL closure,
  architecture-filtered `rocblas/library`, `hipblaslt/library` and `.kpack`
  files, VC++ 2015-2022 CRT DLLs, ROCm licenses and `NOTICE.txt`, then verifying
  clean-`PATH` execution for `strata-poly.exe` and every bundled vision
  executable before writing `BUILD-INFO.json` (`target: windows-x64-amd-polystrata`,
  `gpu_backend: hip`) and `SHA256SUMS`. Packaging verifies dependency loading
  only, not runtime qualification on every target GPU.

### Poly.7 HIP validation (2026-11-02)

On Linux x64 with ROCm 10.1 / hipcc clang 24 and one gfx1100 RX 7900 XT, the
worker was built with `-DSTRATA_ENABLE_HIP=ON` against the KVMem core, and the
encoder with the local `STRATA_VISION_HIP=ON` layer (`gfx1100`). The native
history, sessions and KVMem kernel targets passed; upstream's `poly_fattn_test`
does not compile under HIP because it still uses `CUBLAS_TENSOR_OP_MATH`, so
the build only targets the worker and the KVMem tests. With
Ornith-1.5-35B-A3B Q6_K, q8_0 KV, a 65,536-token budget and a 512 MiB reserve,
a 128,924-token prompt prefilled in 3m30.7s (612.4 tok/s) and answered
correctly while parking 1.31 GiB of history. The follow-up reused 128,403
tokens, moved 521 prompt tokens and answered in 3.74s, capturing Query
`[128403, 128915)` with the page-softmax scorer and one bounded replay. Vision
ran on the GPU (1.38 GiB); the worker and encoder together used 19.53 GiB of
20.0 GiB usable VRAM. These are functional checks on one machine, not a
performance claim.

### Poly.5 candidate validation (2026-10-28)

On Windows x64, CUDA 13.2 / MSVC and architecture 120a, the worker, GDN state
target and KVMem regression targets were built with eight parallel jobs. The
prepared twelve-layer chain reproduced its recorded tree. The frontend suite
passed 354 tests with three skips. Adapter tests cover CUDA/HIP selection,
link dependency ownership, image Query boundaries, assets and UI contracts.
The link tests fail on the original PR's prepared tree and pass after correction.

RTX 5050 Laptop checks passed native kernels, history/session policy, F16/Q8
MTP accepted state, elastic experts and KV reclaim. Full F16/32-token and
Q8/64-token runs each passed twelve forced accepted-prefix cases, plus
cancellation/reset and native-transfer checks. Real HTTP checks passed
Unicode text, separate document/question turns, CPU image encoding with GPU
inference, retained-image follow-up, tool continuation with no Query, and
recovery after a streaming disconnect. The 6,651-token document was sent first;
the subsequent question reused 6,652 tokens, captured Query `[6657, 6673)` and
returned the expected key. These are functional checks, not a performance claim.

On RTX 5060 Ti, GDN state/rollback/continuation/residency/cancellation passed
with `STRATA_GDN_MMA=0` and `1`, using separate identical empty profile seeds.
Two concurrent native sequences also passed with two slots active together;
both retained follow-ups reused prefixes (362 and 386 tokens) without label
cross-contamination.
The optional GDN mode remains off by default. No new AMD hardware, native HIP
compiler, Linux CUDA runtime, SYCL or GPU vision result is claimed here.

### Poly.4 update validation (2026-10-25)

On Windows x64 with CUDA 13.2, architecture 120a and eight parallel build jobs,
the worker and native regression targets build successfully. The server suite
completes 981 tests with 15 skips; the nine adapter tests, ten patch-preparation
tests, browser contracts and shared streaming fixtures pass.

On an RTX 5050 Laptop with Cyber-Tiel-Coder-35B-A3B-MTP UD-Q4_K_XL, the native
checks cover 32/64-token blocks, F16/Q8, graphs on/off, SSD acceptance faults,
accepted KV/recurrent/Mean-K state, bounded replay, elastic workspace lifetimes
and managed MTP. The opt-in GDN checks include an independent double-precision
reference and snapshot/rollback checks; GDN remains off by default.

Separate document/question HTTP turns pass with both block sizes. The document
is identical in both runs; each question reuses 12,684 prefix tokens and reports
the native Query span `[12689, 12705)`. These are correlated functional probes,
not an independent performance comparison. Two concurrent sequences also pass,
with two native slots active together. No poly.2/poly.4 speed comparison or
Linux/HIP/SYCL build is claimed by this Windows CUDA validation.

## Configurable KV management blocks

PolyStrata accepts `--kvmem-block-tokens 32|64` in the native worker and
`tools/polystrata/server.py`. The Windows launcher exposes `-BlockTokens 32|64`,
and the console JSON field is the integer `BlockTokens`. Omission selects 32.
The console's PolyStrata resource settings provide the same choice and verify
the worker capability before launch. Native `KVMEM_BLOCKS` and `/props` report
the effective value. Changing the value requires a service restart; all native
slots, MTP state and retained histories in that process share it.

B, R, sink and recent remain token counts. B must be at least two blocks
(64 for 32-token blocks, 128 for 64-token blocks); B and R round down to the
selected block size with a configuration notice, and R must contain at least one
block. Sink and recent share the unified keep-band contract across all KVMem
backends: omitted, `0`, or `auto` resolves symmetrically via
`min(ceil_div(clamp(ceil(1% * B), 1024, 2048), block), max(1, (B/block)/4)) * block`
(at least one block each), while positive explicit token counts round upward to
whole blocks. `sink + recent` must fit B, `B + R` must fit context, and prefill
is capped at the effective R with a configuration notice. Native `KVMEM_KEEP`,
`INFO`, and `/props` report the effective sink/recent tokens and sources.
For example, B=160, R=32, sink=32, recent=32, prefill=32 is valid with 32-token
blocks. Native Q8 channel groups and the attention sampling cadence stay at 32;
they are independent of KV management blocks.

Smaller blocks refine recall and eviction boundaries. At fixed token budgets
they do not halve the native KV payload. Mean-K entries, feedback page columns,
PageSoftmax workspace and host catalogs grow with the block count; host/SSD
records become smaller. Checkpoint layout identity includes the block size, so
incompatible views are rejected. Existing SSD storage remains process-local.

For the 35B Qwen3.5 MoE shape (10 full-attention layers, 2 KV heads, head dimension
256), 200,000 tokens require 3,125 blocks at 64 or 6,250 at 32. With a resident
B+R of 34,816 tokens, one active slot and an exactly 200,000-token configured
context, the extra persistent GPU workspaces are approximately 28.2 MiB without
MTP, or 29.2 MiB with MTP. If the configured context is 262,144 while the actual
conversation is 200,000, the estimate becomes approximately 32.9/34.0 MiB.
If all 200,000 tokens are resident (B+R=200,000), the estimate is approximately
150.9 MiB without MTP or 157.0 MiB with MTP. Logical context and resident KV
capacity therefore need to be distinguished when comparing memory use.
These are allocation estimates for this shape/settings, excluding CPU catalogs;
expert caching can consume released VRAM and hide the delta in total GPU usage.
They are not quality or end-to-end throughput guarantees.

The implementation is carried as the ordered `block-tokens` patch after
`elastic-mtp`. Verification covers both kernel specializations against an
independent causal softmax reference, partial Mean-K blocks, CUDA Graph reuse,
accepted MTP prefixes, native KV archives, layout rejection and launch/UI paths.
The model HTTP probe in `tools/polystrata/block_tokens_api_test.py` sends the
document first and the question separately, saves requests/responses and per-turn
timings, and requires real prefix reuse and a bounded native Query replay.

The 2026-10-25 RTX 5050 Laptop allocation audit used Q8 KV, context 262,144,
B=32,768, R=2,048 and no MTP. Both block sizes reserved 400 MiB of native KV
and mapped the same 80 MiB initially / 400 MiB at full resident capacity.
The 32-token configuration left 3,698 MiB for the initial expert cache versus
3,732 MiB at 64; both held the same 255 MiB free-memory target. This approximately
34 MiB shift into other allocations agrees with the workspace estimate, and
demonstrates why total GPU usage alone can hide the block-size overhead.

For strict MTP numerical tests, expert placement and scheduling are held fixed
for both prefix evaluations; ordinary production routing is unchanged. Automatic
CPU/GPU scheduling made the original repeated-prefix byte comparison unstable
at both block sizes. Fixed routing produced identical accepted KV, recurrent
state and Mean-K, including the additional 31- and 159-token prefix cases.

## Attention acceleration

The Python launcher, also used by the Windows console, enables upstream
`STRATA_FATTN=1` and `STRATA_FDEC=1` by default. These select flash attention
for prefill and tensor-core attention for decode when the worker supports them.
The native worker checks hardware and scratch-space compatibility and retains
its ordinary attention path when an accelerated kernel cannot run.
Explicit environment values are preserved; set either variable to `0` before
starting the console or Python launcher to disable that path for comparison.
The native startup log confirms whether each accelerated kernel was selected.
These switches do not change the KV budget, generation reserve, KV type or MTP.

The KVMem attention-feedback path splits sampled QK work by page and shares key
loads across grouped query heads. It still normalizes over the complete causal
window and publishes only accepted samples. Its temporary reductions reuse the
existing attention score workspace, so they do not reserve additional expert VRAM.
Unsupported shapes or insufficient scratch retain the original capture kernel.
For Qwen35 GQA8, warps reduce pages independently. Sampled and unsampled decode
use separate CUDA-graph variants so unsampled steps omit feedback kernels and
redundant coordinate updates; sampling and accepted-token boundaries are unchanged.

Host transfer buffers now grow on demand. History checkpoints archive dirty KV
in slices of at most 4096 rows; only a view exchange requires a full-view buffer.
The restore buffer is allocated only when KV is moved back to the GPU. Bounded Query staging
is likewise allocated only for a Query that needs capture. This reduces pinned
RAM pressure without changing the KV budget, history quota, sampling or replay
policy. The declared Host MiB remains a KV payload quota, not a total RAM limit.
See the [RTX 5050 performance report](polystrata-performance-20261024.md) for
paired timings, correctness checks, remaining gaps and runtime provenance.
The [32K follow-up](polystrata-32k-performance-20261024.md) records the next
feedback-kernel and graph optimization, all paired reruns and their variability.

## Block-size validation on 2026-10-25

The final GPU matrix used RTX 5050 Laptop (device UUID retained in local evidence) with
Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL. CUDA 13.2 / MSVC builds used eight
parallel compilation jobs. Earlier RTX 5060 Ti diagnostics are kept separately.

- Both block sizes passed independent F16/Q8 causal-softmax references, Mean-K
  boundary cases and CUDA Graph coordinate replay. The native history/session
  policy tests also passed.
- Full 32/64 Q8 MTP accepted-prefix matrices passed with graphs; 32 F16 passed
  without graphs. Checks include native KV bytes, recurrent state, Mean-K,
  incompatible checkpoint layout rejection, rejected-token sampling, reset and
  bounded Query/replay. The 32 Q8 run also passed SSD restore and acceptance-fault
  invalidation/rebuild.
- 32-token elastic workspace cycles, rollback/retry, cache growth, Pressure and
  Query/replay passed. The MTP/elastic combination preserved logits, draft
  probabilities and accepted state across full/narrow workspace mappings, then
  completed 48 growth cycles. A 4,161-token archive test verified full native
  bytes and a dirty partial tail across the 4,096-row staging boundary.
- The 32-token Q8 HTTP concurrency test reached two simultaneous active slots;
  distinct conversation labels stayed isolated and both follow-ups reused prefixes
  (362 and 386 cached tokens).
- The console, frontend, browser and Windows launcher checks passed, including
  numeric draft persistence, native capability/actual-value agreement, old-worker
  rejection and default-64 behavior. All seven native patch layers reproduced
  their recorded tree hashes through the repository's preparation checker.

The two-stage HTTP probe used identical 12,682-token reference prompts, B=2,048,
R=512, Q8 KV, two MTP drafts and eight CPU threads. Both document replies were
`Received.`; both question replies returned the expected reference key. Each
question reused 12,684 prefix tokens, captured native Query `[12689,12705)` and
replayed `[12689,12714)`. Requests, responses, document text and native logs were
saved separately for each run.

| Block tokens | Document HTTP time | Question HTTP time |
| --- | ---: | ---: |
| 32 | 90.875 s | 3.140 s |
| 64 | 87.625 s | 1.656 s |

These are single-run smoke-test timings, not a throughput benchmark or a general
quality comparison. The 200K figures above are memory estimates, not a 200K recall
test. HTTP concurrency was rerun at C2; C4/C8 and image requests were not rerun.

## Validation on 2026-10-23

- Reconstructed the native patch against the pinned base and verified the resulting tree.
- Built the CUDA worker and native regression targets with eight compilation jobs.
- Ran the Python console, packaging, portability, public-evidence and adapter suites;
  ran the Windows backend launcher contract and the complete PolyStrata launch-plan chain.
- Verified independent scorer/LRFU combinations and explicit Query/replay limits.
- Passed the PolyStrata browser fixtures and JavaScript reasoning/history contract.
- On RTX 5050 Laptop, passed native normalized capture, Query spans, graph positions,
  F16/Q8 page-mass references, history/session planning and shared quota checks.
- On that card, both F16 and Q8 passed separate document and question turns: the
  document reply was `Received.`, the question reused 3438 prefix tokens and returned
  the expected reference key. Requests, responses and native spans are retained locally.
- Q8 MTP accepted-prefix and cancellation checks matched serial native KV bytes,
  recurrent/hidden state and MeanK statistics in the selected one-case regression.

Prior integration validation also covered C2/C4/C8, SSD, acceptance faults and CPU/GPU
vision. Those full matrices were not all rerun for mainline adaptation. No performance
comparison was run as part of this merge validation.

## Native CI coverage

The `polystrata-cuda-build-linux` job prepares and verifies the pinned patch
series, then builds `strata-poly`, `poly_gdn_mma_state_test`, `poly_elastic_test`
and all four `poly_kvmem_*_test` targets against
the same checkout's `kvmem/` core. It uses CUDA 13.2 with an explicit Blackwell
architecture, and the GGML commit pinned by PolyStrata. It does not reuse a
previously installed worker. Compiler caching speeds up repeated builds; build
and test diagnostics are saved as a CI artifact.

The hosted runner has no GPU or model. It executes only the history and session
policy tests; the kernel, MTP, GDN state and elastic targets are compiled and
linked, not executed. Host CI also checks image Query/no-Query boundaries and
the vision log's unload/shutdown lifetime. The CMake dependency-contract test
evaluates both backend branches without compiling HIP; it is not a HIP build.
The separate `polystrata-hip-build-linux` matrix compiles and links the worker
and five regression executables for `gfx1100` and `gfx1201` with ROCm 7.2.4.
It pins the official container digest and BLAS development package versions
and does not execute HIP binaries or access a GPU. Failure in either
architecture fails the aggregate merge gate.
GPU kernel correctness, F16/Q8 MTP boundaries, chunked archive integrity and
two-session model isolation still require local GPU qualification. A successful
CI build is not evidence of inference correctness or performance on its own.

Native code, patches, version pins and CUDA recipe changes trigger this job.
Documentation-only changes may skip it. Its result is included in the existing
`host-and-server-units-linux` aggregate gate, so a failed or unexpectedly skipped
PolyStrata build cannot be reported as a successful native check.

## Known limits

- `truncate_middle: true` is rejected when KVMem is enabled, even for short or image
  prompts. Middle truncation breaks the original history and Query boundaries.
  Remove the setting or set it to `false`; requests exceeding the logical context
  must be shortened. Startup, model switching and config edits validate this
  combination, and request preparation also rejects a stale enabled setting.
  PolyStrata without KVMem retains its native middle-truncation option.

A prior two-stage, 7131-token code-document probe answered both questions correctly
at B2048 and with original full context. B1024 answered the first correctly but
returned `Received.` for the second. Query/replay and prefix boundaries were valid;
this is evidence of a small-budget quality limitation, not a universal B2048 guarantee.
The two questions share a document and are correlated probes.

In the earlier RTX 5060 Ti fixed-output, fresh-process, no-CUDA-graph F16 comparison,
median prefill throughput was 279.8 tokens/s upstream and 259.3 tokens/s integrated
(-7.3%). Decode was 37.96 versus 37.70 tokens/s (-0.7%). The prefill difference remains
unresolved and does not establish a general throughput regression across configurations.

Multi-GPU is unsupported in this integration. Qwen4 supports opt-in
CUDA batch MTP as described above. Batch MTP remains ordinary decode
for Qwen35MoE and Gemma 4; Inkling 2 Mini supports per-slot batch drafting on
workers declaring `inkling2_dspark_batch`. AMD HIP has recorded functional
checks on tested RDNA 3 GPUs, while SYCL has not been validated. SSD history is
process-local. Host limits account for native KV payload and Gemma window-state
images, not total process memory or every auxiliary checkpoint/workspace
allocation.
