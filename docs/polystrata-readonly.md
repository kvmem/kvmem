# ReadOnly QKV recall for Qwen4 Legacy

ReadOnly is an experimental, opt-in policy for a single text generation in the CUDA
`strata-poly` CLI. It addresses a specific failure mode. A page containing an
earlier result can rank low for the current query, get evicted, and remain absent
when the model returns to that result. ReadOnly uses earlier queries to estimate
the cost of eviction and the latest accepted query to decide what to retrieve.

The name refers to observing the prompt. The probe reads causal prefixes without
advancing the model or exchanging pages during prefill. During generation it can
change both the resident KV view and the QSA shortlist. The standard build and
the default runtime path leave this policy off.

## Build and run

From the repository root, with the pinned submodule initialized, use a CUDA
toolchain and the architecture for your GPU. The example targets an RTX 5080.

```sh
python scripts/prepare-backends.py --backend polystrata
cmake -S backends/polystrata/engine -B build/readonly -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_KVMEM_SOURCE_DIR="$PWD/kvmem" -DSTRATA_Q4_READONLY=ON
cmake --build build/readonly --parallel 1 --target strata-poly poly_readonly_policy_test poly_readonly_probe_test
ctest --test-dir build/readonly -R '^poly_readonly_' --output-on-failure
```

Use a comma-separated file of Qwen4 token IDs including the desired chat template.
The prompt must fit strictly below the resident budget. Set the output limit so
prompt plus output fits the context. Use an empty writable spill directory and
choose model placement, host and disk limits appropriate for the machine.

```sh
mkdir -p spill
build/readonly/strata-poly --model "$MODEL" --tokens @prompt.txt \
  --max-context 262144 --max-new 8192 --prompt-batch 128 \
  --seed 43 --temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 \
  --eos-ids 248046,248044 --kv q8_0 --no-draft --no-graphs \
  --window 1 --lookup 0 --tail-skip 0 --kvmem-sessions 1 \
  --kvmem-recall-strategy legacy --kvmem-readonly \
  --kvmem-budget 40960 --kvmem-gen-reserve 1024 \
  --kvmem-block-tokens 64 --kvmem-sink-tokens 64 --kvmem-recent-tokens 64 \
  --kvmem-host-mib 720 --kvmem-disk-path spill --kvmem-disk-mib 4096
```

The example enables observation and QSA refinement even on short runs. To
exercise a pressure exchange, generate beyond the resident budget plus the
append reserve. For example, use a 6,144-token budget with a 5,595-token
prompt and 2,304 output tokens. Set `KVMEM_POLY_PROFILE=1` to log the logical
frontier, pressure flag, selected page count and cold transfers per publication.
Omit `--kvmem-readonly` to run the ordinary policy in the same build.

## Selection and eviction

1. **Collect causal evidence.** Capture post-RoPE Q and K together with V before
   KV quantization. For each sealed 64-token page and KV head, use four
   farthest-first centers and two assignment passes. Average K and V over
   identical members and store signed 8-bit representatives with separate scales.
   A cluster of size $m$ contributes $q^T k/16 + \log m$ to the logits. The
   partial page uses FP16 rows. These calculations approximate attention over
   all available history, including archived pages.
2. **Estimate the cost of dropping a page.** For one head let $O$ be the
   attention output over that history, $a_p$ the total softmax weight on page
   $p$, and $C_p$ its weighted value sum. Removing the page renormalizes the
   remaining weights by $1-a_p$. The sampled influence is

   $$L_p = \frac{\sum_h \lVert(C_{p,h}-a_{p,h}O_h)/\max(1-a_{p,h},10^{-6})\rVert^2}{\max(\sum_h\lVert O_h\rVert^2,10^{-12})}.$$

   Sample every fourth eligible position from row 128, rotating one query
   head per KV group (20 of 160 heads). For each stage with observations
   accumulate $\log(1+1000\,\mathrm{mean}(L_p))$. This limits the influence of
   repeated local use. An unfinished stage counts once. A cold page keeps its
   history. A page without observations keeps its current rank among residents.
3. **Detect a change of focus.** Compare the last two and preceding 32 page
   distributions with Jensen–Shannon divergence on fixed heads. Pool the newest
   three pages. Use the previous 512 valid values for normalization, a 128-value
   warmup, a three-standard-deviation alarm, rearming at 1.5 and a 96-check
   cooldown. An alarm closes a stage even when no exchange follows. Prompt
   observation ends at the recognized Qwen4 assistant suffix, or at prompt end
   for other token streams. It then closes the stage and resets the detector.
4. **Build two budgeted views.** After the first pressure event, a rotating-head
   probe estimates the current normalized squared error. Run the full scan on
   pressure, an alarm, every 64th check, a proxy of at least 0.005 or accumulated
   error plus proxy of at least 0.8. Skipped checks add the proxy to the
   accumulator. Rank by current drop-one error across all heads to nominate
   cold pages. Fill the remaining slots by historical influence. Compare with
   a resident-only proposal using that same eviction order. Both protect the
   first and current pages.
5. **Recheck the complete proposals.** For each view $S$, recompute its softmax
   denominator and measure $E(S)=\sum_h\lVert O_h-O_{S,h}\rVert^2/\sum_h\lVert O_h\rVert^2$.
   For a proposal containing cold pages, add the positive part of the gain
   over the live view to the accumulator. Under pressure publish the lower-error
   budgeted view, preferring residents on ties. Otherwise require a win over
   residents plus either a positive gain with accumulated error at least 1, or
   an alarm with gain at least 0.001. Publication clears the accumulator.
   A generated closing thought delimiter supplies no query. At pressure it
   allows a resident-only trim using frozen history. The existing exchange
   path restores the archived KV payload and verifies the resulting page map.

Within the resident view, the QSA refinement preserves the best 480 quartets
from a 576-quartet shortlist. It estimates deletion error on 96 boundary
candidates together with 32 high-ranked anchors, using the actual Q8_0 KV,
and retains 32 candidates. It restores compact order and preserves the partial
tail. This keeps the original 512-quartet attention budget.

## Scope and cost

- Qwen4-35B-A3B geometry only, with ten attention layers, 16 query heads, two
  KV heads per layer and head dimension 256. One eager, single-GPU request.
  Serving, prefix reuse, Layerwise, graphs, drafting and multimodal input are
  outside this experiment.
- The index addresses 4,096 pages, up to 262,144 logical positions. Use a
  64-aligned resident budget from 256 to 40,960 and a 1,024-token append
  reserve. The probe, staged prompt Q and QSA scratch need about 206 MiB of
  additional device memory outside the KV budget. The device must support at
  least 82,304 bytes of opt-in shared memory per block.
- The observer synchronizes with the GPU and the full scan grows with the
  history. Summary error is a proxy. A restored page can be visible without
  affecting a generated answer. Scope and scratch state end with the CLI call.
- The CLI applies its ordinary output limit. This patch contains no exam data,
  grading code, forced thinking budget, retrieval hints or external callbacks.
