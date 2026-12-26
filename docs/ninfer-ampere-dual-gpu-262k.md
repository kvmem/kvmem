# NInfer on Ampere: two 20 GB cards, 262K context, no P2P

How to build NInfer for `sm_86` (Ampere) and serve a 262,144-token context across two 20 GB cards
that have no peer-to-peer access between them. Measurements for this recipe are in
[the 2026-12-07 benchmark report](benchmarks/ninfer-ampere-dual-3080-262k-20261207.md).

Ampere is compile-checked upstream but not hardware-qualified:
`docs/benchmarks/ninfer-prefill-architectures-20261114.json` lists `sm_75`, `sm_80`, `sm_86` and
`sm_89` under `matrix.not_hardware_tested`, and the packaged binaries and the Docker default target
`sm_120a`. This page covers the `sm_86` build and the KV budget ladder that makes 262K fit on
2 × 20 GB. It does not claim cross-architecture results.

---

## 1. Which code path an `sm_86` build takes

`NINFER_SM120_NATIVE` defaults to `OFF`. With it off, the build sets `NINFER_COMPAT_PATH=ON` and
compiles `NINFER_SM8X_COMPAT=1`, which selects the `mma.sync` compatibility path instead of
upstream's native `sm_120a` routes. Per the comment above the option in `CMakeLists.txt`, that
compatibility path is also the only one that promotes `T2G128` weights into the integer-activation
prefill GEMM.

Turning the option on is a hard error on any architecture other than `120a`:

```
NINFER_SM120_NATIVE requires CMAKE_CUDA_ARCHITECTURES=120a
```

So an Ampere build is the default configuration plus one explicit architecture. There is no
Ampere-specific source change to carry.

## 2. Build

Prepare the backend tree first, then configure out of tree:

```bash
python scripts/prepare-backends.py --backend ninfer

cmake -S backends/ninfer -B <build-dir> -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER=<cuda>/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DNINFER_BUILD_APPS=ON \
  -DNINFER_BUILD_BENCHMARKS=OFF \
  -DBUILD_TESTING=OFF \
  -DNINFER_KVMEM_SOURCE_DIR=<path to the kvmem core>
cmake --build <build-dir> --parallel 16
```

`NINFER_KVMEM_SOURCE_DIR` must point at a KVMem core directory containing
`include/kvmem/memory_contract.hpp`; the configure step fails with a `FATAL_ERROR` otherwise. Leave
`NINFER_SM120_NATIVE` at its default (see §1).

Recorded toolchain for the measured run: GCC 13.3.0, CUDA 13.2 (`13.2.86`), CMake 3.28.3,
Ninja 1.11.1, Release, `--parallel 16` on a 32-core machine.

### 2.1 Dependencies without root

If the machine has no root access, the development packages can be staged as an isolated prefix.
Unpacking the `.deb` files and pointing the build at that prefix is enough; nothing is installed
system-wide.

```bash
mkdir -p <deps>/debs <deps>/root
cd <deps>/debs
apt-get download libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
  libswresample-dev libjpeg-dev libhwloc-dev liburing-dev libcurl4-openssl-dev
for d in *.deb; do dpkg -x "$d" <deps>/root; done
```

Export `PKG_CONFIG_SYSROOT_DIR`, `CFLAGS`/`CXXFLAGS` and `LDFLAGS` against `<deps>/root` before
configuring, and put `<deps>/root/usr/lib/x86_64-linux-gnu` on `LD_LIBRARY_PATH` at run time.
`libswresample-dev` is required in addition to the FFmpeg trio because `libavcodec.pc` and
`libavformat.pc` pull it in.

### 2.2 Three build fixes

Observed once each; check whether they still apply before repeating them.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `CUDA::nvtx3` target not found | the CUDA 13.2 toolkit omits the header-only `nvtx3/` include tree that the CMake target expects | copy `nvtx3/` from the `nvidia-cuda-nvtx-cu13` wheel into `<deps>/root/usr/include/nvtx3` |
| GCC 13: `missing template argument list` on `std::span(observations).subspan(...)` | the parenthesised temporary parses as a declaration (most vexing parse) and CTAD cannot resolve it | give the element type explicitly (`std::span<T>(...)`) |
| `DSO missing from command line` / `undefined reference to inflateEnd` | the staged dev packages ship `.so` symlinks whose runtime package was not unpacked, and the static `libcurl.a` drags in GnuTLS symbols | repair the dangling symlinks, move `libcurl.a` aside, and link with `-Wl,--copy-dt-needed-entries` |

The `std::span` fix is already present in current `master`; the other two are properties of the
staging approach rather than of the source tree.

## 3. KV budget arithmetic

This is the part that decides whether 262K fits. With KVMem enabled, `--kv-capacity auto` is
rejected, and the capacity has to equal the sum of every lane's working set:

```
(budget + gen-reserve) × sessions = kv-capacity
```

`budget` is the selected-history window that stays resident on the GPUs for attention; `gen-reserve`
is the append workspace for the current generation and must be at least `--prefill-chunk`. Everything
older than the window lives in host memory under `--kvmem-host-mib`.

| Tier | `--max-concurrency` | `--kvmem-budget` | `--kvmem-gen-reserve` | `--kv-capacity` | `--kvmem-sessions` | Full-attention window per lane |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single session | 1 | 245760 | 16384 | 262144 | 1 | 262144 |
| Balanced (recorded default) | 2 | 114688 | 16384 | 262144 | 2 | 131072 |
| Throughput | 4 | 45056 | 16384 | 245760 | 4 | 61440 |

All three satisfy the identity. The three tiers trade the same 262K pool between per-session
attention window and lane count; the benchmark report measures what each one buys.

Two constraints that are easy to miss:

- `--kvmem-budget` has a lower bound given by the sink page and the recent span that always stay on
  device. With DFlash2 selected, KVMem raises the recent span to the draft ring, normally 2048, so
  the budget must be at least 2112. The engine reports the effective value at startup, for example
  `KVMEM_DFLASH_RECENT requested=64 effective=2048 ring=2048`.
- `--prefill-chunk` must be a multiple of 128 and no larger than `--kvmem-gen-reserve`.

## 4. Launch

```bash
<ninfer-build>/apps/ninfer-serve <model>.ninfer \
  --model-id <id> --host 0.0.0.0 --port 2363 \
  --devices 0,1 \
  --tensor-parallel --tensor-attention heads --tensor-split 0.5,0.5 \
  --max-context 262144 --kv-capacity 262144 --kv-dtype int8 --gdn-state-fp16 \
  --spec dflash2 --draft-tokens 7 --lm-head-draft \
  --vision --vision-residency cpu --vision-max-merged 1024 \
  --max-concurrency 2 --prefill-chunk 4096 \
  --kvmem --kvmem-budget 114688 --kvmem-gen-reserve 16384 \
  --kvmem-host-mib 32768 --kvmem-sessions 2 \
  --nvfp4-w4a8-int --embedding-residency host \
  --no-thinking --ngram-draft-tokens 0 --device-profile auto
```

Notes that are specific to this card pair:

- **Device order matters.** The first card carries embedding, the output head, the MTP/DFlash2 heads
  and the vision tower. With `--tensor-split 0.5,0.5` the first card ends up at roughly 12.2 GiB of
  weights against 8.3 GiB on the second, which is why an even split is also the tightest one worth
  using.
- **Keep other GPUs out of the process.** Pin the pair with `CUDA_VISIBLE_DEVICES` so a desktop or
  compute card cannot be picked up by device enumeration.
- **`--tensor-attention` only accepts `heads` with KVMem.** `positions` is rejected at startup with
  `KVMem tensor parallelism requires --tensor-attention heads`, so partitioning attention by KV
  position is not available in any KVMem deployment. Without KVMem the value is accepted.
- **A layer pipeline is a slower and less stable option.** Splitting layers across the two cards
  instead of tensor parallelism measured about 1.55× slower and failed a later request inside the
  grouped NVFP4 GEMM with `cudaErrorInvalidValue`.
- **Vision residency is a memory trade, not a speed win.** Moving the tower to host memory drops the
  reported weight total from 21.8 GiB to 20.3 GiB, which is what pays for the 262K int8 pool; the
  first image encode then runs on the CPU.
- **No P2P has a measured consequence.** Transfers between the cards go through host memory, so
  tensor parallelism buys capacity, not bandwidth. See §6 of the benchmark report.

Every start prints the resolved capacity line. Confirming it is the fastest way to tell a good
launch from a silently under-provisioned one. The shape of the line is:

```
INFO  capacity | KV <tokens> tokens, <kv type>, explicit | pages <used>/<total> | runtime <x> GiB | free <y> GiB
```

The `runtime` and `free` fields depend on the whole argument set, not just on the token count: the
same 262,144-token `int8` pool has been observed between 5.06 GiB and 6.44 GiB of runtime,
depending on lane count and residency of the vision tower.

## 5. Failure modes

| Message | Meaning | Fix |
| --- | --- | --- |
| `requested Engine runtime reservation requires <A> bytes, but only <B> bytes are available for runtime capacity on device 0` | the KV pool and lane count do not fit the free VRAM after weights | lower `--kvmem-budget`, lower `--kvmem-host-mib`, move vision to `cpu`, or reduce concurrency |
| `KVMem tensor parallelism requires --tensor-attention heads` | `positions` was requested with KVMem on | use `heads` |
| `--kv-capacity auto` is rejected once KVMem is on | the capacity identity in §3 was left to automatic sizing | compute it from budget, reserve and sessions |
| `FATAL server failed during startup` during a 248K prefill with `fp8` KV | the fp8 pool does not fit at full depth on 20 GB | use `int8` |

A 4-lane tier at `--kv-capacity 262144` missed by about 174 MiB on this pair and had to drop to
`245760`; the identity in §3 makes that predictable instead of trial-and-error.

## 6. Reproducing the recorded numbers

The measured run is pinned to NInfer at `d0da397` plus the KVMem patch series recorded as tree
`10f9fa4feb9191f604e813bb7ec20f9de05e5b2e` (2026-11-08), built `sm_86` as in §2. Current `master`
has moved both the base commit and the KVMem defaults, so the same argv will not reproduce the same
admission behaviour without also pinning those defaults; pass the `--kvmem-*` values from §4
explicitly rather than relying on defaults.

Two further caveats for anyone re-running this on a newer build:

- The KVMem sink/recent defaults and the unified automatic keep policy changed after this
  measurement. A build that takes those defaults will allocate its window differently.
- On a build that includes Flash-Next, the tensor-core attention path for 8-bit keys is not used on
  Ampere or Ada; the integer KV types remain available but take a different route. The recorded
  numbers come from the `mma.sync` compatibility path, not from a Flash-Next build.

## 7. What is not covered

`sm_80` and `sm_89`; three or more cards; cards with NVLink; `fp8` and `rk*` KV at full 262K depth;
concurrency above 4; any accuracy suite beyond long-context access-code recall; restart persistence;
and Windows. Only the decode, prefill, recall and vision numbers in the benchmark report were
measured — everything else here is the configuration that produced them.
