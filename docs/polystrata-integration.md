# PolyStrata integration

The integration pins upstream `v0.2.20-poly.16` at
`bb3381bda362cfac82dd15ae5ff791f95672f9ce`. The ordered patches in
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

### Qwen4 SealKV on CUDA (experimental, one active text request)

Preparing just the PolyStrata backend now supplies all SealKV headers. A CUDA
build of `strata-poly` compiles `strata_poly_sealkv_obj` without a sibling
NInfer checkout or a `STRATA_NINFER_SOURCE_DIR` setting. The private headers,
Apache-2.0 license and source revision are under `engine/src/poly/sealkv/`
in the prepared tree. See `NOTICE` there for the upstream paths and changes.
The Windows CUDA package copies both notices into `licenses/`.

Use a Qwen4-35B-A3B GGUF on one NVIDIA SM80+ GPU. Supply comma-separated token
IDs from the model tokenizer and select either `sk4v4` or `sk4v2` explicitly.

```sh
build-polystrata/strata-poly --model "$MODEL" --tokens "$TOKEN_IDS" \
  --kv sk4v4 --max-context 4096 --max-new 8 --kv-whole \
  --no-graphs --no-draft --lookup 0 --window 1
```

This runs native QSA. For a longer prompt with KVMem Layerwise recall,
increase `--max-context` to 12288 and add these arguments for a 4096-token
budget and RAM-backed 64-token blocks.

```sh
--kvmem-budget 4096 --kvmem-gen-reserve 2048 --kvmem-host-mib 1024 \
  --kvmem-recall-strategy layerwise --kvmem-layerwise-query-scorer qsa_indexer \
  --kvmem-layerwise-prefill-scorer indexer_raw --kvmem-block-tokens 64 \
  --kvmem-sink-tokens 512 --kvmem-recent-tokens 512 --kvmem-verify-transfers
```

For native line-protocol serving, replace `--tokens "$TOKEN_IDS"` with
`--serve`. Without KVMem each request resends its prompt from position zero.
Generic snapshot files and prefix pins are disabled. KVMem Layerwise manages
the sealed pages and edge buffers for retained histories.

For an OpenAI-compatible API, use the Python server with the matching
worker and a GPU UUID from `nvidia-smi -L`.

```sh
python3 tools/polystrata/server.py --source backends/polystrata \
  --worker build-polystrata/strata-poly --model "$MODEL" --gpu "$GPU_UUID" \
  --host 127.0.0.1 --port 18200 --kv-type sk4v4 --context 12288 \
  --budget 4096 --reserve 2048 --host-mib 2048 --prefill 512 \
  --retained-sessions 2 --thinking-mode off
```

The wrapper selects Layerwise, `qsa_indexer`, `indexer_raw`, 64-token blocks,
whole KV allocation and no graphs. Leave at least 192 tokens for generation
reserve and 128 recent tokens. The default history reuse can keep multiple
sessions in RAM. Only one request runs at a time. Use `/v1/chat/completions`
and verify `kvmem.kv_type` and `kvmem.block_tokens` at `/props`.

In the local console, select a compatible PolyStrata CUDA worker and Qwen4
GGUF. Choose **SealKV · sk4v4** or **SealKV · sk4v2** under **Cache & history**.
This applies the required retrieval settings and turns off vision, drafts
and SSD spill. The default format for other launches is unchanged.
Both formats use 4-bit keys. Values use 4 or 2 bits respectively.

### Qwen4 DFlash2 on CUDA

KVMem supports Qwen4 DFlash2 for 1–8 text requests on one CUDA GPU with
legacy recall and Q8_0 KV. Place the matching [RadixArk draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
and its config.json in the same directory. Add these arguments to the usual
Windows launcher options for the model, worker and GPU.

```powershell
-SpeculativeMode dflash2 -DraftTokens 5 -KvType q8_0 -Concurrency 2 `
  -DraftModel 'D:/models/Qwen4-35B-A3B-Dflash2/model.safetensors'
```

### Choosing the draft method

Choose one method per worker. To switch, relaunch the worker with the new
selection. The console remembers the GGUF and safetensors paths separately
while you edit this form. For embedded MTP leave DraftModel empty.

| Mode | Windows options for two concurrent requests |
|---|---|
| Embedded Qwen4 MTP | `-SpeculativeMode mtp -DraftTokens 1 -BatchMtpCap 0 -KvType q8_0 -Concurrency 2` |
| Qwen4 DFlash2 | `-SpeculativeMode dflash2 -DraftTokens 5 -DraftModel PATH -KvType q8_0 -Concurrency 2` |
| No speculation | `-SpeculativeMode none -DraftTokens 0 -Concurrency 2` |

The Python wrapper accepts `--draft-method dflash2 --draft-model PATH --mtp-drafts 5 --concurrency 2`.
The native command uses `--kvmem-mtp --window 6 --dflash2 PATH --batch 2`.
The shared switch allocates verification state. Only the external head proposes
tokens. Check `/props` for `kvmem.dflash2`, `kvmem.batch_dflash2` and
`kvmem.dflash2_drafts`. MTP flags and its draft count stay off in this mode.
DMTP, Layerwise, vision, an explicit draft vocabulary file and batch MTP are
incompatible with DFlash2. The wrapper checks the model pair and the worker's
`qwen4_dflash2_max_concurrency` limit.

### DFlash2 batch scheduling

The configured draft ceiling is 1–7, default 5. Provide at least
`concurrency * (1 + drafts)` prefill rows for batch mode. A launch holds
up to 31 verification rows including one anchor per active slot. These
batch policies leave the single-request worker's own width policy unchanged.

| `KVMEM_POLY_DF2_SCHEDULE` | Behavior |
|---|---|
| `adaptive` (default) | The KVMem server starts at the upstream width. At 7–8 slots an optional probe can test one candidate per slot. Every six nonterminal windows each request can reduce its own ceiling when fewer than half of proposals match, then recover one level at 75% or more. The batch uses the lowest active ceiling. |
| `upstream` | Use the upstream slot-count ladder alone. |
| `fixed` | Use the requested ceiling within the row, model and context limits. |

The default upstream ladder proposes 3 tokens for 1–2 live slots, 2 for 3–4,
1 for 5–6 and 0 for 7–8. At 7–8 slots the target processes one anchor per
slot and the external draft rings stay current. The KVMem server selects
this ladder explicitly by default because the extra rows increased CPU
expert work and CUDA graph captures on the short tool workload.

Set `KVMEM_POLY_DF2_BUSY_PROBE=1` in the KVMem server environment to try
the native high-occupancy probe with the adaptive policy. Leave
`STRATA_POLY_BATCH_DF2_BUCKETS` unset for this experiment. A standalone
native worker with no explicit buckets enables this probe automatically.
With the probe, adaptive scheduling can verify one
candidate per slot at 7–8, keeping the launch within 16 rows. It tracks
the first candidate of the last eight nonterminal proposals per live request.
Once there are at least four observations per slot on average, a pooled
first-match rate below 75% pauses proposals. The target continues processing
one anchor per slot and updates the external draft rings. Each request drops
its first-match history after 12 consecutive anchor-only steps. An explicit
`STRATA_POLY_BATCH_DF2_BUCKETS` setting disables this probe. A new request
starts with fresh feedback. No policy switches to MTP. The target commits
only the accepted prefix.

Windows buffered PLE decode also covers flattened DFlash2 verification
rows that fit the allocated host buffer. If the buffered reader is disabled
or unavailable, normal PLE reads remain available. See the
[local eight-agent comparison](benchmarks/polystrata-dflash2-agents-20261219.md)
for the workload, expert cache settings and verification timings.

The CUDA graph cache distinguishes ordered active slots, compact KV room
buckets and output modes. It never pads with a parked request. Set
`KVMEM_POLY_DF2_GRAPH=0` for a comparison without whole-step replay.
`KVMEM_POLY_BATCH_DF2_METRICS=1` logs widths, anchors and graph use.
The `qwen4_dflash2_schedule` and `qwen4_dflash2_slot_graph` worker
capabilities identify builds supporting these controls.

For controlled tests, `STRATA_POLY_DF2_QUANT` selects `q4_0`, `q8_0` or
`bf16` draft weights. On this Qwen4 model `STRATA_POLY_DF2_VOCAB=248320`
selects the full head. These controls apply to the drafter only.
Use `tools/polystrata/concurrency_test.py` with the usual model, tokenizer
and worker arguments plus `--lanes 2 --dflash2 PATH` to check overlap,
label isolation and retained history. The test reports simultaneous
verification and simultaneous proposal counts separately.

See the [scheduler and precision comparison](benchmarks/polystrata-dflash2-scheduler-20261219.md),
[earlier memory budget tests](benchmarks/polystrata-dflash2-batch-20261219.md)
and [single-request test](benchmarks/polystrata-dflash2-qwen4-20261219.md).

### Changes in poly.16

The [upstream release](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.16)
adds a per-model VRAM ceiling (`--max-vram-mib`), Windows memory pressure
checks during allocation, cold expert prefetch, layer-level cancellation
and XGrammar. KVMem still owns the KV pages, checkpoints and prefix pool.
Managed Qwen4 can use embedded batch MTP or the CUDA DFlash2 path above.
Paged BasinKV remains incompatible with `--kvmem-budget`. The wrapper still
lets the client supply reasoning history. Batched Inkling dSpark does
not advertise grammar support.

Two Windows CUDA choices follow the [RTX 5080 comparison](benchmarks/polystrata-poly16-qwen4-20261218.md).
On cards above 10 GiB, the managed allocator can accept a reduced DXGI
budget when both CUDA and DXGI still have room for the reserve, one more
mapping and a 256 MiB cushion. Existing limits remain in force. On those
cards, KVMem Qwen4 with all cold experts mapped (`--ram-experts-mib -1`)
keeps the load-time read-ahead and skips repeated prefetch during prefill.
Set `STRATA_READ_AHEAD=1` to try upstream prefetch, especially when weights
do not fit in RAM. Physical cards up to 10 GiB keep upstream's small-card
policy. A VRAM reservation on a 16 GiB GPU does not activate that policy.

The local console accepts `["--expert-profile", "counts.bin"]` in PolyStrata
`WorkerArgs`. Relative paths start at the backend root. Use a dedicated file
because the worker reads expert counts and writes updated counts back to the
same path. A new file can be created on the first save.

`ChatTemplateFile` selects the chat template on initial startup as well as
on model switches. With vision enabled, a user turn containing only images
keeps the images and uses the `(0, 0)` no-Query marker. Earlier text can still
provide retrieval anchors. The next text question gets its own query span.

Under `v0.2.20-poly.16` on CUDA, Qwen4 retains resident `DenseTc` prompt scratch by default
(`STRATA_POLY_DENSE_TC_KEEP=1`) and enables wide masked-MMA MMVQ (`STRATA_POLY_WIDE_MMA=1`),
in-place Q8_0 planar repacking (`STRATA_POLY_Q8_PLANES=1`), and linear RO15 read-only verify
(`STRATA_POLY_GDN_RO_VERIFY=1`). Strict byte-exact `window(4) == serial eval(1)` parity checks
(such as `poly_kvmem_mtp_test`) should set `STRATA_POLY_WIDE_MMA=0` to avoid expected 1-LSB
Tensor Core MMA vs scalar MMVQ rounding differences. On Windows KVMem builds, CPU worker threads
preserve the `KVMEM_POLY_SPINS` (default 8,000 iterations) short spin policy rather than upstream's
2,500 us busy-spin default to avoid contention with Qwen4's 32-thread PLE gather pool; set
`STRATA_POLY_CPU_SPIN_US=N` (>0) explicitly to opt in to microsecond spinning. On Windows managed KVMem launches (`tools/polystrata/server.py` and the local console),
`STRATA_POLY_AUTO_PLE_DIRECT=1` is enabled by default alongside `STRATA_POLY_MIRROR=0`: Qwen4
prefill automatically switches to `--ple-direct` (unbuffered direct row reader with a ~100 MiB
cache) when host-resident model bytes (`gguf_bytes - free_vram`) plus `4 GiB` headroom exceed
available host RAM—preserving host RAM for cold experts and KVMem history on 16–32 GB hosts—while
ample-RAM hosts keep upstream's memory-mapped 32-thread gather for prefill. Small decode windows
(`<= 16` rows, including solo AR/DMTP and batched decode) read PLE rows through `DirectIoReader`
(`FILE_FLAG_RANDOM_ACCESS`) with inline dequantization and DMTP prefix prefetch in both modes,
avoiding mmap readahead amplification (set `KVMEM_POLY_QWEN4_BUFFERED_PLE=0` to disable). Pass
`--ple-mmap`, set `STRATA_POLY_AUTO_PLE_DIRECT=0`, or set `STRATA_PLE_DIRECT=0|1|auto` explicitly
to override prefill PLE selection; direct `strata-poly` invocations keep upstream's opt-in default.

Qwen35MoE and Qwen4-35B-A3B (`qwen4exp`) support F16 and Q8_0 for KVMem.
Qwen4 also supports native NVFP4 on NVIDIA CUDA SM80+ with Legacy or Layerwise recall.
Select `nvfp4` in the console, pass `--kv-type nvfp4` to `tools/polystrata/server.py`
or use `--kv nvfp4` with `strata-poly`. The worker must advertise `nvfp4` under
`model_kv_formats.qwen4exp`. In the Linux console, select **Layerwise** and one
NVIDIA GPU for NVFP4. The Linux console's Legacy path uses HIP. Use Q8_0 on
HIP, or run the CUDA server directly for Legacy NVFP4. For concurrent drafting
see [Qwen4 batch MTP](#qwen4-batch-mtp-opt-in).

Each 256-element KV head stores 128 bytes of packed E2M1 and 16 bytes of UE4M3 scales.
Two KV heads use 576 bytes per token per attention layer for K and V together.
QSA pools and recurrent checkpoints are accounted separately. The `--dmtp-weights`
option controls draft weights independently. Upstream `k8v4` belongs to the separate
`strata` engine for Qwen3.8-Flash-Next and is unavailable in `strata-poly`.

To check the packed layout and sampled attention without model weights, build and run
`poly_kvmem_layerwise_test` and `poly_kvmem_kernel_test`. With a local Qwen4 GGUF,
set `STRATA_GPU_EXPERTS` to a fixed positive count that fits and run
`poly_kvmem_layerwise_model_test MODEL.gguf nvfp4 32` and repeat with `64`.
For a model with embedded MTP, use `poly_kvmem_mtp_test MODEL.gguf --nvfp4`
with `STRATA_POLY_WIDE_MMA=0` for byte comparisons.

Gemma 4 uses F16, int8 or int8k.
Inkling 2 Mini (`inkling2_loop` and Unsloth `inkling2`) supports FP16, Q8_0,
FP8 E4M3 and single-sequence Q4_0 KV on Windows CUDA, and FP16 and Q8_0 KV on AMD HIP.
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

Use `--kv-whole` or `STRATA_KVMEM_LAZY_KV=0` for eager allocation. Single-slot
Windows HIP builds also default to eager allocation under fixed KVMem budgets
to avoid WDDM DXGI budget overshoots during runtime KV growth (set
`STRATA_KVMEM_LAZY_KV=1` to opt back into lazy mapping). Frozen expert
placement, budget planning, and configurations without VMM also use eager
allocation. `KVMEM_LEDGER` reports the initial mapped and reserved KV bytes
across sequences. Set `KVMEM_POLY_STORAGE_METRICS=1` to see `KVMEM_RESIDENCY`
with per-slot row counts and total mapped bytes.

### Qwen4 batch startup and checkpoint recovery

With Legacy recall, history reuse and growable KV on a single CUDA GPU,
set `STRATA_KVMEM_ELASTIC_SLOTS=1` to start secondary Qwen4 batch slots
without mapping physical KV pages. The primary keeps its initial mapping.
Virtual reservations and recurrent buffers still exist. The first use of a
slot can incur mapping latency. Other configurations keep their usual
allocation policy. This option leaves completion, handoff and retained
views unchanged. Set `KVMEM_POLY_SESSION_METRICS=1` to check the startup
`KVMEM_ELASTIC_SLOTS` line for `mapped_bytes=0` across secondary slots.

Independently of this switch, a Qwen4 Legacy worker with history reuse
tries to recover the latest sealed checkpoint from the same session on
`KvFull` during primary prefill or solo decode, including MTP acceptance.
The request still returns `ERR`. A retry can reuse the recovered prefix
and may replay the query. If the checkpoint is missing, invalid or
unrestorable, the worker follows the usual reset path. This does not
recover arbitrary device failures or active batch decode.

Run `tools/polystrata/cache_admission_test.py` with `--worker`, `--model`,
`--gpu` and a fresh `--out` per case. Use `--batch-only` with the switch
above to check startup and reuse. Run `--prefill-oom-only`,
`--decode-oom-only` and `--decode-oom-only --mtp-drafts 2` separately
to inject one failure and check the retry in the same worker.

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

## Thinking budget and answer space

The output limit includes thinking, closing the thinking block and writing the
answer. PolyStrata fits this limit to the remaining context before choosing a
thinking budget. The following settings apply to the direct Python launcher.

| Launcher option | Config or request field | Behavior |
|---|---|---|
| `--thinking-budget N` | `reasoning_budget_tokens` | A positive budget below the fitted limit is honored by default. Zero clears the explicit budget. |
| `--no-answer-room` | `answer_room: false` | Disable automatic and fixed reserves. An explicit budget still cannot exceed the fitted limit. |
| `--answer-reserve-tokens N` | `answer_reserve_tokens` | Set a fixed reserve even for short outputs, leaving at least one token for thinking. Zero disables the reserve. |

Request fields override the corresponding service defaults. With no fixed
reserve, automatic protection applies when the explicit budget reaches or
exceeds the fitted limit, or when there is no positive budget and the limit
is at least 1024 tokens or reaches the context boundary. It reserves a quarter
of the limit, with a floor of 512 tokens and a ceiling of half the limit.
Disabling the reserve or leaving very little space can end generation inside
reasoning, before the answer appears.

Chat Completions, Responses and Messages return `strata_thinking_budget` on
generated replies. For streams, read the finish chunk, final response object
or `message_delta`, respectively. For example, with 6144 available output
tokens and a requested budget of 5000, automatic mode honors 5000. Setting
`answer_reserve_tokens` to 1536 instead returns the following decision.

```json
{
  "strata_thinking_budget": {
    "requested_tokens": 5000,
    "effective_tokens": 4608,
    "max_tokens": 6144,
    "context_limited": false,
    "reserved_tokens": 1536,
    "reason": "configured_reserve"
  }
}
```

`requested_tokens` includes inherited defaults. A null `effective_tokens`
means no thinking cutoff was set. The cutoff triggers wrap-up, so actual
token usage can differ. For server-managed tool rounds the decision describes
the final round.

## Qwen4 reasoning history

KVMem disables replay of earlier assistant reasoning by default for Qwen4
(`qwen4exp`). New answers still use the configured thinking mode and effort.
Clients can continue sending `reasoning_content`. Before rendering a prompt,
KVMem excludes historical reasoning and complete leading assistant
`<think>...</think>` blocks, including those on tool calls since the last
user message. It retains visible answers, tool calls, arguments and results.
The same policy applies to token counts and cache lookup. Removing reasoning
can shorten the reusable prefix after a generation.

To opt in, enable **Preserve previous reasoning** in the console or pass
`--preserve-thinking` to `tools/polystrata/server.py`. Older saved profiles
with `PreserveThinking: true` keep that explicit setting. Uncheck it and
save the profile to disable replay. For a single Chat Completions request,
`"chat_template_kwargs": {"preserve_thinking": false}` or `true` overrides
the launch setting. Other PolyStrata model families retain their existing
default.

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
during concurrent decode, select embedded MTP and set **Batch MTP · draft
slots per step** to automatic or a limit. Leaving this control at its default
keeps any existing `"--batch-mtp"` in the native launch argument array. With `tools/polystrata/server.py`, for example, add
`--concurrency 4 --kv-type q8_0 --mtp-drafts 3 --batch-mtp` to an existing
Qwen4 CUDA command. The worker must advertise `qwen4_batch_mtp`. Direct
worker launches also need `--kvmem-mtp`, `--batch 2` through `--batch 8` and
`--window 2` through `--window 4`. The native `STRATA_BATCH_MTP=1` override
is equivalent to passing the batch flag. Remove both to disable batch MTP.
Use `--mtp-drafts 0` with neither override to disable all MTP in the wrapper.

This path requires one CUDA device, Qwen4 with its own embedded head,
legacy recall, Q8_0 or NVFP4 KV and at least two prefill rows per slot. External
draft models and DMTP are unsupported. No active-request threshold changes
the user's choice. The existing solo path can still use its full window.
For NVFP4 use `--kv-type nvfp4 --mtp-drafts 3 --concurrency 4 --batch-mtp`.
The worker must also list `nvfp4` under `qwen4_batch_mtp_kv_formats`. Older
workers with only `qwen4_batch_mtp` retain Q8_0 support. NVFP4 requires CUDA
SM80+ and the model's embedded head. With the Windows launcher use
`-KvType nvfp4 -MtpDrafts 3 -Concurrency 4 -WorkerArgs @('--batch-mtp')`.

### Limit the number of drafting slots

With four concurrent requests, `--batch-mtp --batch-mtp-cap 2` lets at most
two slots draft in each verification step. Slots take turns. The other
requests continue ordinary decoding. `0` uses the worker's row budget.
The wrapper accepts integers from 0 through the configured concurrency.
PowerShell's `-BatchMtpCap 2` enables batch MTP and sets the cap. Omit
`-BatchMtpCap` to leave the existing behavior unchanged. The new control
requires `qwen4_batch_mtp_cap` in the worker's capability report.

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

## Qwen4 draft vocabulary

For Qwen4 MTP or DMTP, choose **Bundled · English and CJK** in the console,
pass `--draft-vocab-file en-cjk` to the wrapper, or use `-DraftVocabFile en-cjk`
in PowerShell. The worker must advertise `qwen4_draft_vocab_file`. The
bundled list is PolyStrata's `terminal/data/draft_vocab.bin` (106,299 IDs).
A packaged frontend resolves it under `data/`. Leave the selection at
**Model default** for the original draft vocabulary.

The wrapper and PowerShell also accept a custom file path. Direct worker
launches take a path, for example `--draft-vocab-file /path/to/draft_vocab.bin`.
Use distinct little-endian signed int32 token IDs from the target tokenizer.
The list must be nonempty and every ID must be in range. A custom list
conflicts with `--draft-vocab`. The verifier retains the full target
vocabulary. Measure acceptance and output quality on the languages you use.

## Legacy capture and session reuse

### Tool-result replay

Legacy tool refresh scores the incoming tool tail before the final prompt
token. If the refresh brings a page back, earlier tail tokens have already
run without that page. With history reuse enabled, text-only requests now
recompute up to the last **96 captured tokens** against the refreshed pages
before processing the final token. This lets references in the tool result
attend to the newly available evidence.

Use `--legacy-tool-replay 32` with `tools/polystrata/server.py` to shorten
the replay, or `--legacy-tool-replay 0` to disable it. The corresponding
worker flag is `--kvmem-legacy-tool-replay N` (0 through 2048). Without an
explicit flag, `KVMEM_POLY_LEGACY_TOOL_REPLAY=0` also disables replay.
The scoring window still follows `KVMEM_POLY_TOOL_REFRESH_TAIL` and the
query limit. A larger replay setting cannot extend that window.

The worker checkpoints the start of the requested suffix. On a successful
swap it restores the prefix and recurrent state, keeps the committed
retrieval round and user anchors, and rebuilds the suffix at its original
positions. It checks that the final page IDs match the chosen view.
This extra forward pass can increase time to first token. Look for
`KVMEM_TOOL_REPLAY applied=1` with the actual row count and forward time.

The Recent window keeps its original start during this rewind. Count
partially filled pages at both boundaries. For example, rewinding three
whole pages out of eight leaves five protected Recent pages at the
checkpoint. Older selected pages stay visible, and appending the suffix
restores the full window. Sink, media and the unfinished append page keep
their normal protection. The worker restores the selected checkpoint KV
without fetching extra history to fill a shifted window. With
`KVMEM_POLY_TOOL_REFRESH_TRACE=1`, `KVMEM_TOOL_REPLAY_VIEW` reports the
initial window, visible rows, restored payload and disk reads.

Replay is skipped if the checkpoint is unavailable, the refresh was
suppressed, a required page is absent, or the suffix plus final token
exceeds the query replay or device limit. Layerwise, ordinary user Query
replay, internal continuations and media prompts keep their existing paths.

### Automatic Legacy tool prefill on CUDA

For eligible text-only Legacy tool returns, the worker runs the prefix
and captured tail in one layer-by-layer read by default. It reuses
nonresident expert weights across the two packs within each layer.

| Environment variable | Unset or `1` | `0` |
| --- | --- | --- |
| `KVMEM_POLY_LEGACY_TOOL_PACKS` | Pair eligible reads | Use separate reads and disable reuse |
| `KVMEM_POLY_LEGACY_TOOL_REUSE` | Reuse weights when reads are paired | Keep paired reads and load weights from the host |

Restart the worker after changing either variable. Empty or unrecognized
values disable the corresponding optimization. Setting `1` still requires
all the normal eligibility checks.

The path requires single-card, single-stream CUDA Qwen4 with Q8_0 KV,
history reuse, frozen expert placement, a pinned host mirror, window 1
and no draft or CUDA graphs. The worker keeps existing launch settings.
For example, workers using CUDA graphs or dynamic expert placement still
use separate reads. The tool checkpoint must coincide with the start of
the captured tail. Both packs must fit the existing append allowance
without an intervening page exchange and stay below the shared expert
prefetch threshold.

The optional scratch buffer holds up to 192 MiB of one layer's weights.
It leaves at least 640 MiB or the configured VRAM reserve, whichever is
larger. With less than 8 MiB left for the buffer or a failed device
allocation, the paired read uses the host mirror.

Each pack keeps its original row count. A native mark captures the
intermediate recurrent state. The worker commits the two sets of KV
versions, key statistics and attention feedback separately, including
when the boundary splits a page. Replay still runs on a successful refresh
under the normal replay rules. Floating-point attention feedback can vary
across runs, including on the default path. Check the resulting Graph
scores, ranking and selected pages before relying on a new configuration.

For diagnostics set `KVMEM_POLY_TOOL_PROFILE=1` to log read sizes, packs,
routing, staging and waits. Level `2` adds CUDA event timing. Check
`KVMEM_TOOL_PACKS` for actual use, scratch bytes and reused bytes.
`KVMEM_POLY_TOOL_AUDIT=1` adds fingerprints and extra readbacks to verify
restored KV and recurrent state. With the audit enabled,
`KVMEM_POLY_TOOL_VALUES=1` logs individual feedback and page scores,
required pages and the chosen set. With `KVMEM_POLY_LOGITS_TRACE` set,
`KVMEM_POLY_TOOL_LOGIT_DUMP` appends the full first-token float logits
to a file. Use a separate private path per worker. These diagnostics add
overhead and can produce large logs.

### Capture and session reuse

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

## Query page quotas

The Web console exposes **Query row aggregation** under **Recall policy** for
Legacy page-softmax with mean GQA aggregation and LRFU off, and for Layerwise
QSA Indexer. Both default to **Page quota** with a 50% peak share (D50).
Changing the split takes effect on the next worker start. The running monitor
uses the percentage reported by the worker.

After protected pages are reserved, native accumulated scores and cross-row
peak scores each rank the remaining pages. Each round takes both prefixes,
counts a shared page once and refills vacancies using the same split. Quotas
round to the nearest page. At an exact half the smaller marginal page ID
wins. Legacy propagates each ranking's scores through the graph separately
before selection. QSA selects independently per layer. The Query span, page
budget, media constraints, replay and decode behavior stay unchanged.

Set `QueryPeakPercent` in launcher parameters, `-QueryPeakPercent` in the
Windows backend launcher, `--query-peak-percent` in the PolyStrata server or
`--kvmem-query-peak-percent` in the native worker. Values are integers from
0 (native) to 100 (peak only). For example, 25 assigns 75% to native scores
and 25% to peaks. Other PolyStrata scorers keep native aggregation and reject
a positive share. Use a matching worker built with the query-quota patch.

## Layerwise on CUDA Qwen4

The patch series extends `native-layerwise` with `qsa-indexer` and `layerwise-mtp-pins`.
Legacy remains the default in the worker, launcher and UI. Discovering
Layerwise support leaves the selected strategy unchanged. The profile qualifies
one CUDA device, one active text or vision request, `qwen4exp`, F16, Q8_0 or NVFP4 KV,
32/64-token pages, RAM history and ordinary decoding, MTP or DMTP. The managed owner
uses original logical RoPE positions and eager execution. Check
`--kvmem-capabilities` on the actual worker. Look for
`recall_strategies.layerwise.current_layer_q=true` and `query_replay=false`.
The launch preview can describe other workers. This profile rejects HIP,
DFlash2, multiple active sequences, split devices, lazy KV growth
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

Set the context to cover both messages and the desired output. Reserve at
least three pages. The five existing Layerwise resource flags control
Mean-K staging, activation spill (must be zero), native stripe staging,
catalog/retained map metadata and feedback descriptors. Default sizes
are 256/0/16/256/128 MiB respectively. The native KV and model state
archives use the ordinary shared Host quota. Resource limits do not
bound total process RSS, model mappings or all CUDA allocations.

Let H be the user start rounded down to a physical page, B the history
budget and R the reserve. With H below B, ordinary streaming prefill admits
the initial document. With H at least B, both live and parked prefix
searches stop at H. The worker restores the exact state and sealed KV at
an eligible checkpoint and computes any gap. The evaluation from H
through the last template token must fit one native prompt batch and
leave one page of R. Question pages and sink must leave a rolling page
in B. The worker rejects oversized evaluations before changing owner.
It never clips the user interval to the Legacy query limit.

During Qwen4 Layerwise prefill, the worker adds the distance to H to the
actual resident length. If that sum exceeds the ordinary prefill limit
(B + R minus two pages), another Pressure is inevitable before H. The
current window can therefore fill to the ordinary limit. At or below that
limit the worker also reserves the complete aligned projection through the
template trailer and one safety page, rounding the available space down
to whole pages. Each Pressure changes the resident length, so admission
rechecks the distance after selection. This leaves the protected tail,
scoring and tool continuation policy unchanged.

For a first text request longer than B + R with one user message and
optional system or developer messages, the frontend can infer a trailing
task. Inside the suffix that fits the aligned evaluation and page budget,
it looks for a heading, a question or a request. It can walk back over
short answer-format directives, fenced schemas and numbered lists. Only
the start changes. The format instructions still belong to the Query.
Adjacent unlabelled questions, requests and numbered tasks can span
paragraphs. A separate labelled exchange, answer, quoted example or
unrelated paragraph stops the search. For example, both questions in
`Where is A17?\n\nWhere is B23?\n\nReturn only the codes.` contribute
to retrieval. The fallback is the final paragraph or the whole admissible suffix.
The full prompt stays intact. If no tail fits, the original Query remains
in effect. An explicit `kvmem_query` always takes precedence. A reasoning
continuation that outgrows the inferred projection drops that inference.

When the caller knows where the task starts, use a character range in the
original final user string. Set `message` to the zero-based message index,
`start` to the first Unicode character and `end` to the exclusive end.
Budget for page alignment, the template trailer and the reserve.

For ambiguous first-turn text, [query_selector.py](../tools/polystrata/query_selector.py)
provides an optional client experiment. Import it with `tools/polystrata`
and the patched `backends/polystrata/terminal` on the Python path. Pass
the tokenizer and the token IDs for the user text alone, including its
original line breaks. Set the window to fit the available projection.

```python
from query_selector import assist_tokens

request = assist_tokens(request, tokenizer, user_ids, complete, window=256)
```

The caller supplies `complete(messages)`, a local, stateless short model
call that returns the content string. Set a timeout, disable thinking and
limit generation to eight tokens. Use a separate conversation. Never
call the server from its own request handler. The classifier sees a
numbered suffix and may select only an existing nonempty line. Invalid
output, timeout or a mismatched suffix leaves the original request intact.
Valid numbers can still refer to the wrong line. A shared worker can lose
prefix reuse, so run this only on eligible over-budget first turns. The
server makes no extra model call on its own.

For recall measurements, send the archive first and ask the question
in a separate user turn in the same conversation. Check actual prefix
reuse, `mode=current_q` and the per-layer Q records. See the
[dense enumeration comparison](benchmarks/polystrata-layerwise-qwen4-20261215-needles.md)
for measured differences and the limits of sparse-index coverage.

By default each attention layer consumes its normalized pre-RoPE Q on the producer
stream. The common page-softmax scorer reads only real question rows.
Each layer gets one independent chronological view. Retained stripes
move on device and only missing K, V, scales and pooled index bytes
are uploaded. The indexer writes current keys after restoration. Native
QSA still selects individual keys for actual attention. Feedback samples
use the same selected IDs, with one distribution per layer and accepted
row. Tool continuations keep accepted question pins. Ordinary Pressure
ranks only resident pages. File protection can separately restore missing
pages of admitted files when an external tool returns.
Checkpoints retain the maps, pins and pressure snapshots with the same
sealed history and recurrent state. Recovery discards partial GPU moves.

For optional native QSA scoring, add these frontend flags to the Layerwise launch.

```text
--layerwise-query-scorer qsa_indexer --layerwise-prefill-scorer indexer_raw
--layerwise-indexer-half-life 4096
```

The worker uses the corresponding `--kvmem-layerwise-*` flags. Query and
prefill scoring are independent. Defaults are `mean_k` and `attention`.
`qsa_indexer` ranks pages using each layer's native index projections for
up to the last 1024 user rows. The complete aligned evaluation must still
fit. Pass `--layerwise-query-scorer qsa_indexer` to `layerwise_probe.py`
to check every layer's source and the scored row count. `indexer_raw` uses
the indexer's prefill feedback. A positive half-life in tokens selects
a decayed mean and requires `indexer_raw`. Zero keeps the raw sum.

### Vision and GPU Overlay

Use the `vision_residency` list under `recall_strategies.layerwise`. Supply a matching
`--vision-worker` and `--mmproj`. Use `--vision-device cpu`, `--vision-device gpu`
for a resident encoder, or `--vision-device gpu --vision-elastic` for GPU Overlay.
Only the encoder borrows expert cache space. Layerwise KV stays fixed.

For each selection, reserve whole image groups newest first after the question and
sink, before optional file pins. Leave one rolling page. Pressure can only protect
pages resident on every layer. A new Query can restore groups from RAM.
If the aligned evaluation would start inside an image, extend it back to a safe page.
An expanded multimodal evaluation that exceeds the atomic limits streams as prefill
without a cold Query. Check `KVMEM_LAYER_MEDIA` and `KVMEM_LAYER_REQUEST`.
Image-only messages use the ordinary no-Query path.

### Qwen4 MTP and DMTP

For a worker advertising `recall_strategies.layerwise.speculative.mtp`,
replace `--draft-method none` in the frontend launch with
`--draft-method mtp --mtp-drafts 3 --layerwise-mtp-history first-layer`.
The native equivalents are `--kvmem-mtp --window 4 --kvmem-layerwise-mtp-history first-layer`.
The window includes the target token and one to three draft candidates.
The native MTP layer follows the first target layer's page IDs and moves
its own KV, scales and pooled index data. Each target layer scores its
own history. Only accepted rows advance the parser and feedback. A
rejected draft extending into the next page contributes no extra column.
Use `--verify-transfers` for native byte checks and `KVMEM_LAYER_VERIFY`
records of the offered and accepted rows.

When `speculative.dmtp.available` is true in the Layerwise profile, use
`--draft-method dmtp --dmtp-dir DIR --mtp-drafts 7` for up to seven candidates.
The native window includes the target row. Set the directory explicitly and
leave `STRATA_POLY_DMTP_DIR` unset. Both modes accept a matching external MTP
GGUF via `--draft-model FILE` if the selected mode advertises `external_mtp_gguf`.
A top-level Legacy capability alone does not enable these combinations.

To exercise OCR, retained prefixes, eviction and image replacement with the
standard `tools/polystrata/vision_test.py` assets, add `--layerwise qsa_indexer`
or `--layerwise mean_k`. For the Overlay and DMTP combination add
`--vision-device gpu --vision-elastic --dmtp-dir DIR --mtp-drafts 7`.

### Recent file reads and edits

On a worker advertising `working_set_pins` and `dynamic_pin_budget`, the Python frontend can
prioritize recent file activity from structured calls in text chat history.
All step windows default to zero. An example for a 32K history budget is

```text
--pin-edit-steps 20 --pin-reread-steps 40 --pin-read-steps 20 --pin-ratio 0.20
```

Each assistant turn advances the step counter. The frontend considers
edits, redundant reads, then other reads. Tool results become eligible on
the next assistant turn. Every request replaces the candidate list, so
expired pins also disappear after a session switch.

At each Query or Pressure decision the worker subtracts the union of the
existing protected pages from each layer's history budget. This includes
Sink, Recent, any protected question pages already in history and a required
partial tail. New Query rows use the separate generation reserve. They do
not reduce the history budget again.

`--pin-ratio` sets the maximum fraction of this remaining space (default
0.20, range 0 to 1, up to six decimal places). The worker rounds down to
whole blocks. An explicit `--pin-cap` supplies a second ceiling in tokens,
also rounded down. The smaller limit wins. Saved settings that contain
`cap_tokens: 8192` keep that ceiling. Omit the cap to use only the ratio.
Zero for either limit disables file pins.

For 1024 tokens each of disjoint Sink and Recent and no other protected
pages, the default limits in tokens are

| History | Dynamic | 32-token blocks | 64-token blocks |
| ---: | ---: | ---: | ---: |
| 4096 | 2048 | 384 | 384 |
| 8192 | 6144 | 1216 | 1216 |
| 16384 | 14336 | 2848 | 2816 |
| 32768 | 30720 | 6144 | 6144 |
| 65536 | 63488 | 12672 | 12672 |

Each file span must fit in every layer. The worker charges only pages
outside the protected union and counts shared file pages once. A span
that cannot fit is skipped in full. Unused space stays available to the
normal selector without a separate KV allocation.

When a tool returns, a read may become eligible after some of its pages
have already been evicted. With pins and history reuse enabled, the
frontend marks an external tool result for a worker advertising
`pin_repair=1`. After live prefix reuse or restoration of the saved
checkpoint maps, the worker checks whole spans against every layer's
budget, including protected image groups and a partial tail. Before
appending the result, it can reload only missing pages of the admitted
spans from the same version of sealed RAM history. The other slots
compete on resident prefill scores. All layers publish together.
A complete resident set needs no transfer. Internal generation and
prefill resumes do not trigger repair. Older workers keep resident-only
pins. A new user Query can still select missing file pages at its
aligned evaluation boundary.

`KVMEM_PIN_RESTORE` reports restored layer-pages (summed across target
layers), actual upload bytes including the draft plane, and elapsed
milliseconds. This transfer is separate from ordinary Pressure. No
cached decode Q is used. Without accepted prefill scores the attention
policy skips repair and records `KVMEM_PIN_SKIP`.
Check `KVMEM_WORKING_SET` for candidate counts and request limits.
`KVMEM_PIN_BUDGET` reports the dynamic budget, proportional and effective
ceilings, added and overlapping pages, and remaining dynamic tokens by
stage and layer. Check `KVMEM_PIN_COVERAGE` for actual coverage and
`KVMEM_LAYER_PRESSURE` for `cold=0`.

To exercise both continuation paths, start a fresh server with the default
model alias, Q8_0 KV, 32-token pages, 4096 + 2048 tokens, prefill 512,
history reuse, two retained sessions, thinking off, the step settings
above and `--verify-transfers`. Run
`python tools/polystrata/working_set_smoke.py --port PORT --worker-log LOG --output NEW.json`.
Add `--mtp` for embedded MTP and `--layerwise-query-scorer qsa_indexer`
for QSA. With a 64-token worker, pass `--block-tokens 64` to the probe.
Add `--park-first` to test the first repair after a session switch.
The probe saves requests, replies and native evidence per turn.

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
combinations at startup (`--basinkv`, `--kv-resident` and `--kv q4_0`).
External MTP GGUF overrides and CUDA DFlash2 have separate
validation paths. Windows AMD HIP console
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

### Managed prefill

Multi-slot workers prefill one bound sequence at a time. They can
merge a query when no other slot is generating. While other slots
generate, keep the prefix boundary so the scheduler can run decode
steps there. PLE rows are immutable and shared across slots. The
residual path usually applies to a long first request because the
scheduler limits each prefill piece to 512 tokens or less while
other slots are generating.

Managed prefill uses the capabilities of each read. GPU names, expert
quantization, KV format, draft choice and fast decode kernels do not
select these optimizations. Existing model and backend support rules
still apply. The quality presets are unchanged.

| Switch | When it runs |
| --- | --- |
| `KVMEM_POLY_PREFILL_QUERY` | A fresh text prefix and one passive user query fit in one native call. Capture only the requested rows. Keep the planner's limits for checkpoints, images and replay. Layerwise requests use their own boundaries. |
| `KVMEM_POLY_PREFILL_RESIDUAL` | The CUDA per-layer reader needs more than two residual packs and can borrow up to 1 GiB via VMM. The existing host path handles larger or unavailable loans. Grouped reads keep their own storage. |
| `KVMEM_POLY_QWEN4_PREFILL_PLE` | Windows automatically selects Direct for a Qwen4 PLE table. Read distinct missing rows in batches, scatter them in token order and use half of the existing row budget for exact prompt hits. Failed reads fall back to Direct for the entire batch. |

Set a switch to `0` before starting the worker to turn off that path.
The two shared switches accept the earlier `KVMEM_POLY_QWEN4_PREFILL_QUERY`
and `KVMEM_POLY_QWEN4_PREFILL_RESIDUAL` names when the new names are
unset. Disabling `KVMEM_POLY_QWEN4_BUFFERED_PLE` also disables prompt
buffering. Both `STRATA_POLY_AUTO_PLE_DIRECT=1` and `STRATA_PLE_DIRECT=auto`
can use buffering when their usual memory checks select Direct. Explicit
`--ple-direct` and `--ple-mmap` keep their original behavior. Active
read-ahead or a nondefault cache size takes precedence. Specifying the
defaults (`STRATA_QWEN4_PLE_AHEAD=0` and `STRATA_PLE_CACHE_ROWS=1048576`)
does not disable buffering. Other architectures do not allocate this cache.

A loan ends with the prompt. When the resident window fills and the
next appends fit in the two original slots, the worker can return it
earlier. It accounts for the expert space released by that loan and
checks current headroom before growing the cache. HIP memory policy
and decode kernel eligibility are unchanged.

Batch boundaries and CPU/GPU expert placement can change floating-point
results. Greedy output can differ across runs. To inspect the actual
paths, use `--kvmem-verify-transfers` in a validation run and look for
`prefill_query`, `prefill_residual`, `prefill_return` and the PLE reader
message. Avoid timing with transfer verification enabled.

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

Workers reporting `inkling2_dspark_q8` accept Q8_0 masks, Markov weights
and joint projections as well as the BF16 mask in the matching dSpark
release. The launcher inspects tensor types, so a file whose name contains
Q8_0 but whose projection tensors use legacy formats remains compatible
with older workers. Select the draft using `--mtp-drafts 3 --draft-model
/path/to/dspark-Inkling-2-Mini-Q8_0.gguf`. The target KV format is independent.
The loader expands the mask to F32 and the first Markov and joint projection
weights to BF16. It copies pre-quantized second Markov weights directly.
File size savings therefore differ from runtime memory savings.

The draft's full-attention layer keeps at most `--kvmem-budget` history rows
and 64 extra rows for temporary writes in each slot. Draft weights and
temporary compute buffers are shared. Each slot keeps its own draft KV and
feature ring in VRAM. `--kvmem-gen-reserve` applies to the target model. Startup rejects a prefill batch larger than the full-attention
draft ring. Position tags keep overwritten draft rows out of attention.
Drafting resumes after a fresh feature row on checkpoint restore. Acceptance
and throughput depend on the workload and expert residency.

## Inkling 2 Mini

Select **PolyStrata · Inkling 2 Mini** with a Mainline_Support (`inkling2_loop`)
or Unsloth (`inkling2`) GGUF. On Windows CUDA, choose `q4_0` in the KV
selector or pass `--kv-type q4_0 --concurrency 1 --mtp-drafts 0` to the
wrapper. Use `-KvType q4_0 -Concurrency 1` in PowerShell or `--kv q4_0`
with the native worker. This requires NVIDIA SM80+, Inkling Flash Attention
and a worker listing `q4_0` under `model_kv_formats.inkling2_loop`. Leave
`STRATA_INK_FLASH` enabled. Retained sessions can share one active slot.

For Mini's eight heads of dimension 128, each Q4_0 key or value row stores
512 bytes of packed codes and 64 bytes of FP16 scales. Together K and V use
1,152 bytes per token per full-attention layer, down from 2,176 in Q8_0.
The native archive stores these rows unchanged. Physical GPU page rounding
and recurrent checkpoints affect total memory separately.

FP16 decoding on Windows CUDA or AMD HIP, and FP8 on Windows CUDA,
support up to eight active requests and 16 retained conversations,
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
See [launch and package instructions](multi-backend.md#polystrata-接入).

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

The hosted runner has no GPU or model. CUDA CI requires the SealKV object
target, verifies both advertised service formats and checks that an invalid
speculative window fails before GPU initialization. It also runs the history and session
policy tests. The kernel, MTP, GDN state and elastic targets are compiled and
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
