"""Replay kvmem-vllm's native indexer oracle in the C++ host test.

Run with the kvmem-vllm Python environment and pass the built qsa_indexer_test.
kvmem-vllm is a reference only. The production worker has no Python dependency.
"""
from itertools import product
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import torch
from vllm_kvmem.core.config import KVMemConfig
from vllm_kvmem.core.memory import RequestMemory
from vllm_kvmem.serving.authority import query_score_frame
from vllm_kvmem.serving.qsa_indexer_pressure import RawIndexerHistory
from vllm_kvmem.serving.qsa_indexer_scoring import _logits, _score_layer
from vllm_kvmem.serving.qsa_indexer_window import ordinal_scores
from vllm_kvmem.serving.step_layerwise import forced_first


def oracle():
    memory = RequestMemory("reference", KVMemConfig(block_tokens=32, select_budget=32768, gen_budget=16384,
                                                    repository_blocks=4096, sink_blocks=1, recent_blocks=1))
    fence = SimpleNamespace(query=lambda: True, synchronize=lambda: None)
    records = []
    for count, base in ((49152, 0), (16384, 32768)):
        spans = memory.begin_append(count, base)
        records.extend(SimpleNamespace(handle=s.handle, count=32) for s in spans)
        memory.attach_completion(fence)
        assert memory.commit_append(count)
        if len(records) < 2048:
            memory.select({}, action=False, max_tokens=32768)
            memory.attach_completion(fence)
            assert memory.commit_selection()
    with query_score_frame(memory, records, (), 32768) as frame:
        allowed = torch.tensor(frame.score_mask, dtype=torch.bool)
    order = {r.handle.slot: i for i, r in enumerate(records)}

    def pick(ranks):
        selected, _ = forced_first(memory, records, ranks, torch.zeros_like(allowed), allowed, (), set(), 32768)
        assert len(selected) == 1024
        return sorted(order[i] for i in selected)
    return memory, pick


def check(q, keys, history, first, top, width, mode, peak, tie, pick=None):
    groups = len(keys)
    positions = torch.arange(first, first + len(q))
    starts = torch.arange(groups) * 4
    blocks = (history + width - 1) // width
    owners = torch.where(starts < history, starts // width, blocks)
    credit = torch.where(starts < history, (history-starts).clamp_max(4)/4, 1.).double()
    policy = ("mass", "hits", "raw")[mode]
    primary, secondary = _score_layer(q, positions, keys, starts, owners, credit, blocks, top,
                                      policy, tie, "max" if peak else "sum", group_tile=4096)
    ranks = ordinal_scores(primary, secondary)
    expected = pick(ranks) if pick else []
    parts = [[history, first, len(q), groups, 4, top, width, mode, int(peak), int(tie), len(expected)*width],
             _logits(q, keys).flatten().tolist(), primary.tolist(), secondary.tolist(), ranks.tolist(), expected]
    return " ".join(str(x) for values in parts for x in values) + "\n"


def check_pressure():
    memory = SimpleNamespace(block_tokens=32, select_budget=128, gen_budget=64)
    ref = RawIndexerHistory(SimpleNamespace(memory=memory, prefill_attention_interval=32,
                                           prefill_attention_stride=8))
    generator = np.random.default_rng(17)
    cases = []
    for i in range(64):
        history = list(range(0, (i+1)*32, 32))
        active = history if i < 6 else [0, *history[-5:]]
        starts = list(range(0, len(active)*32, 32))
        rows = ref.rows(i*32, 32, starts[-1])
        masses = generator.integers(0, 128, size=(len(rows), len(active))).astype(np.float32) / 8
        assert ref.accept((i+1)*32, 32, 32, rows, starts, active, starts[-1], masses)
        values = [len(active), *active, *masses.flatten().tolist(), *ref.scores_for(history)]
        cases.append(" ".join(map(str, values)) + "\n")
    result = subprocess.run([sys.argv[1], "--raw"], input="".join(cases), text=True,
                            stdout=subprocess.PIPE, check=True)
    assert result.stdout.splitlines() == ["ok"] * len(cases)


def main():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(2026)
    q = torch.randint(-2, 3, (4, 4, 128), generator=generator).bfloat16()
    keys = torch.randint(-2, 3, (35, 128), generator=generator).bfloat16()
    q[0].zero_()
    keys[1] = keys[0]
    cases = [check(q, keys, 130, 136, 6, *cfg) for cfg in product((8, 16, 32, 64), range(3), (0, 1), (0, 1))]
    memory, pick = oracle()
    for i, (rows, gap) in enumerate(((1, False), (8, False), (64, False), (1, False), (8, True), (64, True))):
        g = torch.Generator().manual_seed(173+i)
        q = torch.randn(rows, 4, 128, generator=g).bfloat16()
        if i == 3:
            q.zero_()
        first = 65536 - rows if gap else 65536
        keys = torch.randn((first + rows)//4, 128, generator=g).bfloat16()
        cases.append(check(q, keys, 65536, first, 512, 32, 0, True, True, pick))
    assert memory.close()
    result = subprocess.run([sys.argv[1], "--replay"], input="".join(cases), text=True, stdout=subprocess.PIPE,
                            check=True)
    assert result.stdout.splitlines() == ["ok"] * len(cases)
    check_pressure()
    print("Matched 48 reduction cases, 6 full 64K per-layer windows (4 live, 2 tool-gap) and 64 raw prefill commits.")


if __name__ == "__main__":
    main()
