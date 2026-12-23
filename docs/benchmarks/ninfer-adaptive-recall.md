# Adaptive Recall with Temporal Retention

A recent query can be a good guide to the next calculation and a poor guide to the evidence needed later. In a long physics run, all four tracked early conclusions came back into the working set at least once. Only two were still visible when the model wrote the corresponding answers. The policy below reserves a small part of the existing selection budget for evidence from different parts of the reasoning trace.

## How selection works

1. During eager Legacy decode, stage the normalized pre-RoPE BF16 queries before rotation. Advance the ring only after the corresponding candidate is accepted. The ring holds 32 committed rows and one staging row. It occupies 6.1875 MiB in the device plan for the supported geometry. Prompt prefill and injected control appends do not feed the ring. A gap resets the live row count.
2. At decode pressure, compare recent Q with the existing Mean-K index over **all** evaluated pages, including those on the host or SSD. Fold query heads within each GQA group and average cosine scores across KV heads and full-attention layers. The existing memory session restores cold selections and publishes the working set.
3. Every 128 logical positions, compare adjacent normalized query directions. A distance above the prior rolling 90th percentile can refresh the selection if at least 24 samples exist, history has been evicted, the last selection was at least 384 positions ago, and pressure is more than 128 positions away. The history holds 64 distances.
4. At the first natural reasoning close or forced budget close, refresh before consuming the pending close token or injecting control rows. Rank complete generated pages between the fixed prefix and recent tail. For each token, add the reciprocal running occurrence count for each available unigram, bigram and trigram ending there. A page receives twice its own sum plus the sums of its immediate neighbors. Break ties by earlier page ID.
5. Divide eligible pages into 16 consecutive intervals. With 64 retention slots, take up to three top pages per interval, then fill the remaining slots from the global ranking. Keep these pages until the request ends. Each refresh still reranks the other slots by recent Q. Overlaps count once. The scorer sees token IDs only and has no question boundaries, answer key or task-specific rules.

The measured selection budget is 640 pages of 64 tokens. The sink takes 88 pages and the recent tail takes 64. Temporal retention takes 64 of the remaining 488, leaving 424 for semantic ranking. The separate append reserve is 1,024 tokens. A page that was evicted earlier can be selected for retention at the boundary. If the full history already fits, the boundary skips the transfer.

The retention quota is capped at the minimum of 64, one third of flexible slots (rounded down) and the number of eligible pages. The per-interval minimum scales as `floor(3 × quota / 64)`. To bound temporary CPU storage, the retention pass skips boundaries beyond 81,920 logical positions. Token IDs outside the 19-bit range also skip that pass. Adaptive Q ranking remains available.

## Enabling it

Set `NINFER_KVMEM_ADAPTIVE_RECALL=1` in the NInfer worker environment before startup. Look for `KVMem Legacy adaptive recall with temporal retention enabled`. Unset the variable for standard Legacy behavior. This switch enables both mechanisms. The query-only research comparator below was a separate prototype.

The initial integration supports the Qwen3.5-family text path with 16 full-attention layers, 24 Q heads, 4 KV heads and dimension 256. It requires single-rank eager Legacy decoding, a single lane, SSD tiering, 64-token pages, a nonempty recent tail and flexible capacity. Speculative decoding, CUDA graphs and Layerwise remain on their existing paths. Requests with media pages skip capture. State is reset for each request and is never serialized into a prefix snapshot.

Relevant worker arguments from the experiment, in addition to the model and a writable SSD directory supplied with `--kvmem-disk-path`, were

```text
--max-context 81920 --max-concurrency 1 --prefill-chunk 128
--no-prefix-reuse --gdn-state-fp16 --embedding-residency host
--spec none --no-cuda-graph --kv-dtype rk4v4
--kvmem --kvmem-recall-strategy legacy --kvmem-budget 40960
--kvmem-gen-reserve 1024 --kvmem-sink-tokens 5632 --kvmem-recent-tokens 4096
--kvmem-host-mib 720 --kvmem-disk-mib 4096 --kvmem-sessions 1
--default-thinking-budget 65536 --default-max-tokens 73728
```

## Historical experiment

Two instrumented NInfer builds based on `5fe3107` ran once each on Windows with one RTX 5080 and the same Qwen3.8-27B GSQ-RCO IQ3_S artifact. Both received the same 5,624-token Chinese physics exam prompt. Generation had no network, tools or reference answers. Both used seed 42, temperature 0.6, top-p 0.95 and top-k 20. Both produced 65,536 reasoning tokens followed by 25 forced control positions. The recorded reasoning checksums matched. GPT graded the submitted answers afterward against the same reference and partial-credit rubric.

| Measurement | Adaptive Q alone | Adaptive Q with temporal retention |
|---|---:|---:|
| Exam score out of 100 | 68 | **75** |
| Multiple choice / written points | 22 / 46 | 30 / 45 |
| Early conclusions ever restored | 4/4 | 4/4 |
| Visible immediately before reasoning closed | 1/4 | 1/4 |
| Missing targets restored at close | 1/3 | **3/3** |
| Visible when writing the corresponding choice | 2/4 | **4/4** |
| Correct choices among the four tracked | 2/4 | **4/4** |
| Still visible at submission | 1/4 | **4/4** |
| Final answer tokens | 3,629 | 4,046 |
| Decode positions/s, entire generation | 49.00 | 48.26 (−1.52%) |
| Decode positions/s, same 1,024-position answer interval | 46.11 | 44.59 (−3.30%) |
| Selection events / cold pages restored | 36 / 4,006 | 39 / 4,377 |
| Total selection / swap time, seconds | 1.19 / 11.15 | 1.32 / 12.14 |
| Worker dedicated GPU memory peak, MiB | 12,014.5 | 12,014.5 |
| Worker resident memory peak, MiB | 4,357.8 | 4,358.3 |
| Process tree peak commit, MiB | 16,505.2 | 16,507.4 |

The first four correct intermediate conclusions were at logical positions 5,730, 6,006, 6,235 and 6,350 (pages 89, 93, 97 and 99). Visibility uses the last published resident page table before each choice. A page can be present without influencing the output. Questions 2 and 4 gained four points each. Question 15 lost one point. The other scores were unchanged.

The full decode rate includes the control segment. The matched interval runs from generated position 66,560 up to 67,584, excluding the prompt. Different answer lengths, logging and separate runs affect timing. These measurements describe a single paired workload. They do not establish general accuracy gains or compare against stock Legacy. Rarity can favor early noise or preserve an incorrect conclusion. Every retained page also reduces capacity for current-query matches.

## Checks on this port

The portable tests exercise interval coverage, tie breaking, overlap, partial pages, changing Q, incomplete indexes, drift warm-up, cooldown and pressure suppression. An offline replay reconstructed equality classes from the recorded token byte spans and checked their rolling hashes. At the forced boundary there were 65,535 evaluated output positions and one pending token. The portable selector reproduced all 64 recorded page IDs in the original order.

The port uses the repository's pinned NInfer base `474a055c`. The replay checks the retention decision only. The whole GPU workload has not been rerun on this port. The prototype used a larger staging buffer. This implementation plans a single staging row and clears history across control gaps.
