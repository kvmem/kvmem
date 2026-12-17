"""Reproduce or verify the portable repository subset from a local kvmem-vllm clone."""
import argparse
from pathlib import Path
import subprocess

REV = "3e318906f02cbd60477efe2fe9266d442a189154"
HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[1] / "include/kvmem"


def extract(repo):
    def read(path):
        return subprocess.check_output(
            ["git", "-C", repo, "show", f"{REV}:third_party/qw3/{path}"]
        ).decode()

    def omit(body, first, following):
        start = body.index(first)
        return body[:start] + body[body.index(following, start):]

    def adapt(path, body):
        notice = (f"// Adapted from kvmem/kvmem-vllm {REV}, third_party/qw3/{path}\n"
                  "// Apache-2.0. Portable subset in namespace kvmem. See third_party/kvmem-vllm/README.md.\n")
        return notice + body.replace("qw3", "kvmem")

    yield HERE / "LICENSE", read("LICENSE")
    for path in ("include/qw3/kvmem_repository.hpp", "src/kvmem_repository.cpp"):
        dest = PUBLIC if path.endswith(".hpp") else HERE / "src"
        yield dest / Path(path).name, adapt(path, read(path))

    # Keep the score function, configuration and flags used by the repository
    # worker. Leave the separate, dense-ID GC worker in the upstream tree.
    path = "include/qw3/kvmem_gc.hpp"
    body = read(path).split("    struct View {")[0] + "};\n} // namespace qw3\n"
    yield PUBLIC / Path(path).name, adapt(path, body)
    path = "src/kvmem_gc.cpp"
    body = read(path).split("KvMemGc::Lease::Lease")[0].rstrip() + "\n} // namespace qw3\n"
    body = omit(body, "#include <cstdio>", "namespace qw3")
    yield HERE / path, adapt(path, body)

    # Omit only the optional NvmeKvTier release callback in this worker.
    path = "include/qw3/kvmem_repository_gc.hpp"
    body = read(path).replace("class NvmeKvTier;\n\n", "")
    body = omit(body, "// Complete the optional NVMe", "} // namespace qw3")
    yield PUBLIC / Path(path).name, adapt(path, body)
    path = "src/kvmem_repository_gc.cpp"
    body = read(path).replace('#include "qw3/nvme_kv_tier.hpp"', '#include <utility>')
    body = omit(body, "KvMemRepositoryGc::Release kvmem_repository_storage_release", "namespace {")
    yield HERE / path, adapt(path, body)

    path = "tests/kvmem_repository_test.cpp"
    body = read(path).replace('#include "qw3/nvme_kv_tier.hpp"', '#include <algorithm>')
    body = omit(body, "static void nvme_resource_bundle()", "static void concurrent_payload_reuse()")
    body = body.replace("        nvme_resource_bundle();\n", "").replace("400 NVMe bundles / 4 slots, ", "")
    yield HERE / path, adapt(path, body)
    path = "tests/kvmem_repository_gc_test.cpp"
    body = omit(read(path), '#include "qw3/kvmem_store.hpp"', "#include <algorithm>")
    body = omit(body, "static void store_background_continuation()", "int main()")
    body = omit(body, "        store_background_continuation();", "        std::cout")
    # Match the unsigned flags in the test's ternary under -Wextra.
    body = body.replace("KvMemGc::Mandatory : 0)", "KvMemGc::Mandatory : 0u)")
    yield HERE / path, adapt(path, body)
    path = "tests/kvmem_gc_test.cpp"
    body = omit(read(path), '#include "qw3/kvmem_store.hpp"', "#include <iostream>")
    body = omit(body, "template<class F>", "static void policy()")
    body = body.split("static void reader_and_rescue()")[0] + "\nint main() { policy(); }\n"
    yield HERE / path, adapt(path, body)


def verify_cuda_fences(repo):
    # The optional CUDA adapter reuses the transfer/consumer synchronization
    # from the selector restore path, with a backend callback for native DMA.
    # Check that both halves remain verbatim and surround that callback.
    original = subprocess.check_output(
        ["git", "-C", repo, "show", f"{REV}:csrc/restore_pack.cu"]
    ).decode()
    original = original[original.index("check_cuda(cudaEventRecord(entry, consumer)"):]
    original = original[:original.index("} catch")]
    lines = [line.strip() for line in original.splitlines() if line.strip()]
    if len(lines) != 6 or "cudaMemcpyAsync" not in lines[2]:
        raise SystemExit("Unexpected upstream restore fence sequence")
    lines[2] = "copy(transfer);"
    adapter = (PUBLIC / "detail/cuda_transfer.hpp").read_text()
    for line in lines:
        if line not in adapter:
            raise SystemExit(f"Missing or reordered upstream fence in cuda_transfer.hpp: {line}")
        adapter = adapter.split(line, 1)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--write", action="store_true", help="regenerate the checked-in subset")
    args = parser.parse_args()
    verify_cuda_fences(args.repo)
    for dest, content in extract(args.repo):
        if args.write:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content.encode())
        elif dest.read_bytes() != content.encode():
            raise SystemExit(f"Imported source differs from {REV} at {dest}")
