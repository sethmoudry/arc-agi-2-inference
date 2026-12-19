#!/usr/bin/env python3
"""Probe the SGLang DCP GroupCoordinator collectives on four ranks.

Run with torchrun on the target host. The default backend is NCCL and each
process joins one of the DCP pairs [0, 1] or [2, 3]. Use --backend gloo to
check the group and payload contract on a CPU host. CUDA graph checks run only
with NCCL unless --no-graph is set.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist


PAIR_RANKS = [[0, 1], [2, 3]]


def _check_payloads(group, global_rank: int, capture: bool) -> dict:
    pair = PAIR_RANKS[global_rank // 2]
    pair_rank = pair.index(global_rank)
    device = group.device

    packed = torch.arange(512, dtype=torch.int64, device=device)
    packed = packed.view(1, -1).expand(3, -1).contiguous() + global_rank * 10_000
    gathered = group.all_gather(packed, dim=1)
    expected_gather = torch.cat(
        [
            torch.arange(512, dtype=torch.int64, device=device)
            .view(1, -1).expand(3, -1).contiguous() + source * 10_000
            for source in pair
        ],
        dim=1,
    )
    if not torch.equal(gathered, expected_gather):
        raise AssertionError(f"INT64 all-gather mismatch on rank {global_rank}")

    send = torch.empty((2, 32), dtype=torch.uint8, device=device)
    for destination, destination_global in enumerate(pair):
        send[destination].fill_(global_rank * 16 + destination_global)
    # PyNccl narrows dim 0 into equal chunks. Pass a flat buffer so each
    # destination gets 32 bytes; a [2, 32] tensor would send one byte per peer.
    send_flat = send.reshape(-1)
    receive_flat = torch.empty_like(send_flat)
    group.all_to_all_single(receive_flat, send_flat)
    expected_a2a = torch.stack(
        [
            torch.full(
                (32,), source * 16 + global_rank,
                dtype=torch.uint8,
                device=device,
            )
            for source in pair
        ]
    )
    if not torch.equal(receive_flat.view_as(expected_a2a), expected_a2a):
        raise AssertionError(f"UINT8 all-to-all mismatch on rank {global_rank}")

    if capture:
        if device.type != "cuda":
            raise RuntimeError("CUDA graph capture requires a CUDA device")
        graph_input = packed.clone()
        graph_send = send_flat.clone()
        graph_receive = torch.empty_like(graph_send)
        graph = torch.cuda.CUDAGraph()
        with group.graph_capture() as context:
            with torch.cuda.graph(graph, stream=context.stream):
                graph_gathered = group.all_gather(graph_input, dim=1)
                group.all_to_all_single(graph_receive, graph_send)

        # Change captured inputs before replay. This verifies that graph replay
        # executes the collectives again, rather than returning captured values.
        graph_phase = 1
        graph_input.copy_(torch.arange(512, dtype=torch.int64, device=device)
                          .view(1, -1).expand(3, -1).contiguous()
                          + global_rank * 10_000 + graph_phase * 100_000)
        for destination, destination_global in enumerate(pair):
            send[destination].fill_(global_rank * 16 + destination_global + graph_phase * 64)
        graph_send.copy_(send.reshape(-1))
        graph.replay()
        torch.cuda.synchronize(device)
        expected_graph_gather = torch.cat(
            [
                torch.arange(512, dtype=torch.int64, device=device)
                .view(1, -1).expand(3, -1).contiguous()
                + source * 10_000 + graph_phase * 100_000
                for source in pair
            ],
            dim=1,
        )
        expected_graph_a2a = torch.stack(
            [
                torch.full(
                    (32,), source * 16 + global_rank + graph_phase * 64,
                    dtype=torch.uint8,
                    device=device,
                )
                for source in pair
            ]
        )
        if not torch.equal(graph_gathered, expected_graph_gather):
            raise AssertionError(f"captured INT64 all-gather mismatch on rank {global_rank}")
        if not torch.equal(graph_receive.view_as(expected_graph_a2a), expected_graph_a2a):
            raise AssertionError(f"captured UINT8 all-to-all mismatch on rank {global_rank}")

    return {
        "global_rank": global_rank,
        "pair": pair,
        "pair_rank": pair_rank,
        "int64_all_gather": "pass",
        "uint8_all_to_all": "pass",
        "cuda_graph_capture_replay": "pass" if capture else "skipped",
        "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--no-graph", action="store_true")
    args = parser.parse_args()

    if args.backend == "nccl":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(args.backend, timeout=timedelta(seconds=90))
    from sglang.srt.distributed.parallel_state import init_model_parallel_group

    global_rank = dist.get_rank()
    group = init_model_parallel_group(
        PAIR_RANKS,
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        backend=args.backend,
        use_pynccl=args.backend == "nccl",
        use_custom_allreduce=False,
        use_mscclpp_allreduce=False,
        use_torch_symm_mem_allreduce=False,
        group_name="pair_split_p2p_probe",
    )
    result = _check_payloads(
        group,
        global_rank,
        capture=(args.backend == "nccl" and not args.no_graph),
    )
    print(json.dumps(result, sort_keys=True), flush=True)
    dist.barrier()
    group.destroy()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
