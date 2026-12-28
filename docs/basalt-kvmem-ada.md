# Community integration: Basalt / Basalt-Ada (Ada, 16 GB)

This page tracks an independent community port that applies KVMem-style paged KV management to the Basalt-Ada dense engine for Muse Glimmer 1.5 30B STQ. It is not part of the official KVMem backends and is not maintained by the KVMem maintainers.

- **Repository:** [evilroc-pixel/Basalt-KVMem-4080-STQ](https://github.com/evilroc-pixel/Basalt-KVMem-4080-STQ)
- **Base engine:** Basalt-Ada `v0.11.0-ada.1` (`sm_89`), with selected Basalt-4090 `sm_89` kernels
- **Target hardware:** single NVIDIA RTX 4080 16 GB (also expected to be relevant to other 16 GB Ada cards)
- **Model:** Muse Glimmer 1.5 30B STQ-Trellis, 2.00–3.50 bpw packs, KvMem v3.1 adaptation, `--kv int8`

## What the port adds

- 64-token paged KV with `--kv-pager kvmem`, `--kv-resident` and `--kv-far-budget` controls for the dense Muse Glimmer stack.
- Pinned host-RAM far KV chunks with J+2 prefill DMA and scoring-based recall during long prefill.
- Optional vision-encoder spill: KV cells are moved out of VRAM while images are encoded, then restored for decode, reducing peak VRAM pressure on 16 GB cards.
- Low-VRAM startup guards, dynamic vision staging and image-resize retry paths for 16 GB operation.

## Short smoke measurements

Measured on RTX 4080 16 GB with `--kv int8`, `--spec 16`, `--vision dynamic`, `BASALT_STQ_PROMPT=i8`, `BASALT_STQ_MAPPED=light` and a 6K-token prompt followed by a 384-token prose continuation. These numbers are short-prompt smoke checks, not full-context prefill throughput:

| Build | Context | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| STQ 3.0 | 200K | 3068 | 79.5 |
| STQ 3.0 | 400K | 3062 | 77.0 |
| STQ 3.0 | 1M | 3053 | 75.7 |
| STQ 3.5, unbound | 200K | 3030 | 75.4 |
| STQ 3.5, unbound | 400K | 3027 | 77.4 |
| STQ 3.5, standard | 200K | 2984 | 75.4 |
| STQ 3.5, standard | 400K | 2996 | 79.2 |

See the repository README and `CREDITS.md` for full flags, limitations, attribution and license notes. Basalt-derived code is MIT; KVMem is Apache-2.0. This community adaptation is not endorsed by or affiliated with the upstream projects.