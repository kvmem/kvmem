"""Compare publication, Mean-K, archive bytes and V reuse against kvmem-vllm 3e31890 on CPU.

Use the reference checkout with its host extension built, from the repo root:
    $VLLM/.venv/bin/python -B kvmem/tests/compare_vllm_capture.py "$VLLM" "$CAPTURE_TEST"
"""
import argparse
import difflib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def reference_trace(checkout, tmp_path):
    # Reuse the upstream fake DMA slots, real CaptureRuntime, CPU archive and
    # RequestMemory. Only the successful native commit is instrumented.
    sys.path[:0] = [str(checkout / "src"), str(checkout / "tests")]
    from test_request_publication import close, fixture, packet
    from test_authority import drain
    from vllm_kvmem import _native
    from vllm_kvmem.serving.restore_reuse import layer_plan

    if not Path(_native.__file__).resolve().is_relative_to(checkout):
        raise RuntimeError(f"Wrong reference extension: {_native.__file__}")

    runtime, a, b, archive = fixture(tmp_path, batched=False)
    trace = []
    # The fixture starts both owners with one committed block. Report all
    # positions relative to this common prefix, as in the C++ scenario.
    base = a.history_end

    def observe(memory):
        commit = memory.commit_append

        def traced(accepted):
            begin = memory.history_end
            done = commit(accepted)
            if done:
                delta = memory.history_end - begin
                trace.append(f"publish {memory.request_id.upper()} {begin - base} {delta}")
            return done

        memory.commit_append = traced

    def history():
        trace.append(f"history {a.history_end - base} {b.history_end - base}")

    try:
        observe(a.memory)
        observe(b.memory)
        slow = packet(runtime, [("a", base, 4)], rejected=(2,), ready=False)
        # Poison the rejected rows so a later acceptance at the same logical
        # positions cannot disguise an early copy. Header: five int64s.
        kv = slow.download.payload[5 * 8:]
        kv[:32].view(2, 4, 4)[:, 2:] = 255
        kv[32:].view(2, 4, 2)[:, 2:] = 255
        # A's second packet is ready but cannot pass its predecessor. B
        # shares that second DMA slot and can publish independently.
        packet(runtime, [("a", base + 2, 3), ("b", base, 3)], rejected=(2, 1))
        if runtime.drain_requests(None, wait=False):
            raise RuntimeError("vLLM drained A before its DMA completed")
        history()
        slow.download.query = lambda: True
        if not runtime.drain_requests(None, wait=False):
            raise RuntimeError("vLLM still has pending work after both DMAs completed")
        history()
        assert runtime.rejected == {"a": 4, "b": 1}
        assert not runtime.downloads.pending
        # Only the tail block contains rows accepted during this scenario.
        for name, owner in (("A", a), ("B", b)):
            _, means = owner.mean_keys()
            tail = means[:, -1].flatten().tolist()
            trace.append(f"mean {name} " + " ".join(f"{x:.9g}" for x in tail))
        tail = next(r for r in a.records.values() if r.history_begin == base)
        assert tail.count == 3 and not tail.archived
        packet(runtime, [("a", base + 3, 3)], rejected=(2,))
        assert runtime.drain_requests(None, wait=False)
        drain(a)
        assert tail.count == 4 and tail.archived and tail.raw is None
        raw, values = a.read_record(tail.handle)
        trace.append(f"archive A {raw.contiguous().view(values.dtype).numpy().tobytes().hex()} "
                     f"{values.numpy().tobytes().hex()}")

        # Compare V hits only. Moved K rows have backend-specific RoPE rules.
        previous = [(i, 1, i * 32, 32, i * 32) for i in range(4)]
        proposed = [(i, 1, i * 32, n, d * 32) for d, (i, n) in enumerate(((0, 32), (2, 32), (3, 7)))]
        hits, *_ = layer_plan(previous, proposed, 128, 128)
        trace.append("reuse V " + " ".join(str(pos // 32) for pos in hits))
        return trace
    finally:
        close(runtime, (a, b), archive)


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable the vLLM fixture's assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_checkout", type=Path)
    parser.add_argument("capture_test", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        expected = reference_trace(args.vllm_checkout.resolve(), Path(tmp))
    actual = subprocess.check_output(
        [args.capture_test.resolve(), "--trace"], text=True, timeout=30
    ).splitlines()
    if actual != expected:
        raise SystemExit("\n".join(difflib.unified_diff(
            expected, actual, fromfile="vllm", tofile="kvmem", lineterm=""
        )))
    print("Capture trace matches vLLM")
    print(*actual, sep="\n")


if __name__ == "__main__":
    main()
