# Domain-Scoped CI Pipeline

The `Server and UI compatibility` workflow routes every pull request and push to
only the domain jobs affected by its diff, while keeping all three required
branch-protection check names (`host-and-server-units-linux`,
`ui-linux (lightweight)`, and `ui-linux (full)`) green and enforced.

## Change Routing Rules

- **Documentation only** (`README*.md`, root license files, `docs/` text/images,
  `scripts/**/README*.md`): skips compilation and tests (`run_ci=false`).
- **Offline evidence / benchmark JSONs** (`docs/benchmarks/*.json`,
  `backends/radiance/tests/cpu_image_evidence_test.py`, CI classifier tests):
  runs only the fast `changes` job checks.
- **Console / launcher / UI**:
  - `console-python`: runs Python unit tests in parallel across
    `ubuntu-24.04` and `windows-latest` on PRs (plus `ubuntu-22.04` on
    `master`, manual dispatch, and daily scheduled runs), plus
    `scripts/windows/test-launcher.ps1` on Windows.
  - `console-browser-linux`: runs the single Linux Playwright sweep (`npm test`
    with concurrent test execution) in parallel with `console-python` and
    `ui-linux`.
  - `console-browser-windows`: runs the Windows-specific launcher browser suite
    (`ui/test-launcher.cjs`) and pure-Node unit tests in parallel with
    `console-python`.
  - `ui-linux (lightweight)`: runs the SvelteKit lightweight build and
    `npm run test:chat` only when UI or `llamacpp` frontend sources change.
  - `ui-linux (full)`: builds the upstream full UI only when UI or `llamacpp`
    frontend sources change; otherwise fast-passes.
- **Per-backend isolation**:
  - `tools/polystrata/**` runs the standalone ~40s `polystrata-python` job
    without C++/CUDA/HIP compilation.
  - `backends/polystrata`, `backends/patches/polystrata*.patch`, or the
    `polystrata` record in `backends/versions.json` run `polystrata-python`,
    `polystrata-cuda-build-linux`, and `polystrata-hip-build-linux` (`gfx1100`,
    `gfx1201`).
  - `backends/radiance/**` or `backends/patches/radiance-*.patch` run
    `radiance-host-contracts`.
  - `backends/ninfer`, `backends/patches/ninfer-*.patch`, or the `ninfer`
    record in `backends/versions.json` run `ninfer-pinned-sources`.
  - `llamacpp` server/adapter changes run `host-linux`, `host-windows` (with
    `LLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_MTMD=ON` and Ninja), and
    `cuda-build-linux` (retaining single-TU host fast paths for
    `tools/llama-kvmem-server.cpp` and `llamacpp-nariq-mtp-shared-output.patch`).
  - Shared core (`kvmem/**`, `CMakeLists.txt`) fans out to all native backend
    consumers without triggering unrelated UI builds.
- **Fail-closed safety**: unknown paths, path traversals, renames out of source
  into docs, unparseable `backends/versions.json` or workflow diffs, missing
  commit ranges, `workflow_dispatch`, and daily `schedule` runs always enable
  all domains.

## Cache Hygiene

Heavy compiler caches (`cuda-build-linux`, `polystrata-cuda-build-linux`,
`polystrata-hip-build-linux`, `host-linux`) and browser/npm caches are keyed per
backend via `.github/scripts/cache_key.py`, restored read-only on pull requests
(`actions/cache/restore@v5`), and saved only on `master`
(`actions/cache/save@v5`) to stay well below GitHub's 10 GiB repository cache
quota.

Validate the classifier and APT bootstrap locally with:

```bash
python tests/test_ci_changes.py
python tests/test_ci_apt.py
```
