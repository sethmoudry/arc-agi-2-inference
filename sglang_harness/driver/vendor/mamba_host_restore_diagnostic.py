"""One-shot equality check for completed compact Mamba host restores."""
from __future__ import annotations

import json
import os
import threading
from typing import Any

import torch

_LOCK = threading.Lock()
_PLANS: dict[tuple[int, int], dict[str, int | None]] = {}
_REQUEST_NODES: dict[int, dict[str, int | None]] = {}
_DONE = False
_STARTED = False
_SNAPSHOT_ACTIVE = False
_SNAPSHOT_PAIRS: list[tuple[Any, int, int]] = []
_SNAPSHOT_LAYER_NUM: int | None = None
_SNAPSHOTS: dict[tuple[int, int, int], list[tuple[str, torch.Tensor, torch.Tensor]]] = {}
_SNAPSHOT_ERROR: str | None = None
_COUNTS = {"completed_copies": 0, "tensor_checks": 0,
           "tensor_mismatches": 0, "position_mismatches": 0, "node_mismatches": 0}


def _slots(indices: torch.Tensor) -> list[int]:
    return [int(value) for value in indices.detach().to("cpu").reshape(-1).tolist()]


def _node_position(node: Any) -> int | None:
    position = 0
    seen = set()
    while node is not None and getattr(node, "parent", None) is not None:
        if id(node) in seen:
            return None
        seen.add(id(node))
        key = getattr(node, "key", None)
        if key is None:
            return None
        try:
            position += len(key)
        except TypeError:
            return None
        node = node.parent
    return position


def register_restore_request_node(req: Any, checkpoint_node_id: int) -> None:
    """Record the cache match carried by the request before load-back.

    TreeCore exposes node IDs, not node objects. The hit length comes from
    the request's actual cache match, independently of the checkpoint path.
    """
    if _DONE or req is None or not diagnostic_armed():
        return
    try:
        match_node_id = int(req.best_match_node)
        checkpoint_id = int(checkpoint_node_id)
        hit_position = len(req.prefix_indices) + int(req.host_hit_length)
        with _LOCK:
            _REQUEST_NODES[checkpoint_id] = {
                "request_node_id": match_node_id,
                "hit_position": hit_position,
            }
    except Exception as exc:
        _emit_line("WARN mamba_host_restore_match", {"error": str(exc)})


def register_host_restore_plan(node: Any, host_indices: torch.Tensor,
                               device_indices: torch.Tensor) -> None:
    """Keep node checkpoint positions for the later, completed L2 transfer."""
    if _DONE or not diagnostic_armed():
        return
    position = _node_position(node)
    if position is None:
        return
    node_id = int(getattr(node, "id", -1))
    with _LOCK:
        request = _REQUEST_NODES.pop(node_id, None)
    for host_slot, device_slot in zip(_slots(host_indices), _slots(device_indices)):
        with _LOCK:
            _PLANS[(host_slot, device_slot)] = {
                "checkpoint_position": position,
                "hit_position": request.get("hit_position") if request else None,
                "node_id": node_id,
                "request_node_id": request.get("request_node_id") if request else -1,
            }


def _start_reporter() -> None:
    global _STARTED
    with _LOCK:
        if _STARTED:
            return
        _STARTED = True
    _emit_line("SGLANG_FEATURE mamba_host_restore_diagnostic",
               {"enabled": True, "once_per_rank": True})

    def report() -> None:
        while True:
            threading.Event().wait(60)
            with _LOCK:
                counts = dict(_COUNTS)
            _emit_line("SGLANG_COUNTER mamba_host_restore_diagnostic", counts)

    threading.Thread(target=report, daemon=True).start()


def start_diagnostic() -> None:
    """Start the boot marker and minute counters when the feature is enabled."""
    if os.environ.get("SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC") == "1":
        _start_reporter()


def diagnostic_armed() -> bool:
    """Return true when enabled and any optional arm file is present."""
    if os.environ.get("SGLANG_MAMBA_HOST_RESTORE_DIAGNOSTIC") != "1":
        return False
    arm_file = os.environ.get("SGLANG_MAMBA_HOST_RESTORE_ARM_FILE")
    return arm_file is None or os.path.isfile(arm_file)


def begin_restore_snapshot(transfers: list[Any], layer_num: int) -> bool:
    """Select the first armed Mamba restore for immutable stream snapshots."""
    global _SNAPSHOT_ACTIVE, _SNAPSHOT_PAIRS, _SNAPSHOT_LAYER_NUM
    if not diagnostic_armed():
        return False
    with _LOCK:
        if _DONE or _SNAPSHOT_ACTIVE:
            return False
        selected = [transfer for transfer in transfers if _mamba_transfer(transfer)]
        if not selected:
            return False
        pairs = []
        try:
            for transfer in selected:
                hosts, devices = _slots(transfer.host_indices), _slots(transfer.device_indices)
                if hosts and devices:
                    pairs.append((transfer, hosts[0], devices[0]))
        except Exception:
            return False
        if not pairs:
            return False
        _SNAPSHOT_ACTIVE = True
        _SNAPSHOT_PAIRS = pairs
        _SNAPSHOT_LAYER_NUM = layer_num
        return True


def _snapshot_pairs(include_layers: bool, model_layer: int | None,
                    include_siblings: bool) -> None:
    global _SNAPSHOT_ERROR
    try:
        for transfer, host_slot, device_slot in _SNAPSHOT_PAIRS:
            key = (id(transfer), host_slot, device_slot)
            entries = _SNAPSHOTS.setdefault(key, [])
            for name, source, destination in _state_tensors(
                    transfer, host_slot, device_slot, _SNAPSHOT_LAYER_NUM,
                    include_layers=include_layers,
                    model_layer_only=model_layer, include_siblings=include_siblings):
                # clone() is queued on the current H2D stream. The following
                # layer event or finish event orders consumers after this copy.
                entries.append((name, source, destination.detach().clone()))
    except Exception as exc:
        _SNAPSHOT_ERROR = repr(exc)


def snapshot_restore_siblings() -> None:
    """Snapshot slot-wide Mamba siblings before the first layer event."""
    if _SNAPSHOT_ACTIVE and not _DONE:
        _snapshot_pairs(False, None, True)


def snapshot_restore_layer(layer_id: int) -> None:
    """Snapshot this layer's recurrent state before releasing its event."""
    if _SNAPSHOT_ACTIVE and not _DONE:
        _snapshot_pairs(True, layer_id, False)


def _emit_line(prefix: str, value: dict[str, Any]) -> None:
    encoded = (prefix + " " + json.dumps(value, sort_keys=True, separators=(",", ":"))
               + "\n").encode("utf-8")
    if len(encoded) <= 4096:
        try:
            os.write(1, encoded)
        except Exception:
            pass


def _state_tensors(transfer: Any, host_slot: int, device_slot: int,
                   layer_num: int | None = None, *,
                   include_layers: bool = True,
                   model_layer_only: int | None = None,
                   include_siblings: bool = True):
    host_pool, device_pool = transfer.host_pool, transfer.device_pool
    cache = device_pool.mamba_cache
    layout = host_pool.layout
    prefix = "draft" if bool(getattr(transfer, "is_draft", False)) else "recurrent"

    def host_slot_view(tensor):
        if layout in ("page_first", "page_first_direct"):
            return tensor[host_slot].squeeze(1)
        return tensor[:, host_slot]

    if include_layers:
        for device_layer, host_layer, model_layer in _layer_pairs(transfer, layer_num):
            if model_layer_only is not None and model_layer != model_layer_only:
                continue
            yield (f"{prefix}.temporal", host_slot_view(host_pool.temporal_buffer)[host_layer],
                   cache.temporal[device_layer, device_slot])
        for index, host_tensor in enumerate(host_pool.conv_buffer):
            for device_layer, host_layer, model_layer in _layer_pairs(transfer, layer_num):
                if model_layer_only is not None and model_layer != model_layer_only:
                    continue
                yield (f"{prefix}.conv[{index}]", host_slot_view(host_tensor)[host_layer],
                       cache.conv[index][device_layer, device_slot])
    if include_siblings:
        for spec in getattr(host_pool, "slot_sibling_specs", ()):
            if spec.host_buffer is None:
                continue
            # Slot siblings are copied as one packed all-layer slot. Their
            # layer axis can include full-attention layers outside mamba_map.
            yield (f"{prefix}.sibling:{spec.name}", host_slot_view(spec.host_buffer),
                   spec.device_layers[:, device_slot])


def _layer_pairs(transfer: Any, layer_num: int | None = None):
    cache = transfer.device_pool.mamba_cache
    mapper = getattr(transfer, "layer_mapper", None)
    layer_num = layer_num if layer_num is not None else cache.temporal.shape[0]
    is_draft = bool(getattr(transfer, "is_draft", False))
    for model_layer in range(layer_num):
        host_layer = mapper(model_layer) if mapper is not None else model_layer
        if host_layer is not None:
            host_layer = int(host_layer)
            device_layer = 0 if is_draft else host_layer
            yield device_layer, host_layer, model_layer


def _mamba_transfer(transfer: Any) -> bool:
    host_pool = getattr(transfer, "host_pool", None)
    return (host_pool is not None and hasattr(host_pool, "temporal_buffer")
            and hasattr(host_pool, "conv_buffer")
            and hasattr(getattr(transfer, "device_pool", None), "mamba_cache"))


def verify_completed_host_restore(transfers: list[Any], finish_event: Any,
                                  layer_num: int | None = None) -> None:
    """Synchronize and verify the first completed recurrent/draft host restore."""
    global _DONE
    if not diagnostic_armed():
        return
    _start_reporter()
    with _LOCK:
        if _DONE:
            return

    # Qwen4-Exp MTP uses one full-attention layer and has no recurrent draft
    # state. Verify every Mamba transfer that the checkpoint actually restores.
    selected = [transfer for transfer in transfers if _mamba_transfer(transfer)]
    if not selected:
        return
    with _LOCK:
        if _DONE:
            return
        _DONE = True

    record = {
        "status": "WARN", "rank": _rank(), "completed_copies": 0,
        "tensor_checks": 0, "tensor_mismatches": 0, "position_mismatches": 0,
        "node_mismatches": 0, "checkpoint_position": None, "hit_position": None,
        "checkpoint_node_id": None, "hit_node_id": None,
        "host_slot": None, "device_slot": None, "slot_pairs": [],
        "state_components": [], "layer_mappings": [],
    }
    try:
        # The event is recorded after all recurrent and slot-sibling H->D copies.
        finish_event.synchronize()
        for transfer in selected:
            hosts, devices = _slots(transfer.host_indices), _slots(transfer.device_indices)
            if len(hosts) != len(devices):
                record["tensor_mismatches"] += 1
                continue
            # Check one completed slot per Mamba transfer. Mamba transfer state
            # contains all recurrent target layers for the shared pool.
            for host_slot, device_slot in list(zip(hosts, devices))[:1]:
                record["completed_copies"] += 1
                if record["host_slot"] is None:
                    record["host_slot"] = host_slot
                    record["device_slot"] = device_slot
                with _LOCK:
                    # The recurrent target transfer uses the registered checkpoint plan.
                    plan = _PLANS.get((host_slot, device_slot))
                pair = {"host_slot": host_slot, "device_slot": device_slot,
                        "group": "draft" if bool(getattr(transfer, "is_draft", False)) else "recurrent"}
                pair["layer_mappings"] = [
                    {"model_layer": m, "device_layer": d, "host_layer": h}
                    for d, h, m in _layer_pairs(transfer, layer_num)
                ]
                record["layer_mappings"].extend(
                    dict(mapping, group=pair["group"], host_slot=host_slot,
                         device_slot=device_slot)
                    for mapping in pair["layer_mappings"]
                )
                if plan is not None:
                    pair["checkpoint_position"] = plan["checkpoint_position"]
                    pair["hit_position"] = plan["hit_position"]
                    pair["checkpoint_node_id"] = plan["node_id"]
                    pair["hit_node_id"] = plan["request_node_id"]
                    pair["request_node_id"] = plan["request_node_id"]
                    if record["checkpoint_position"] is None:
                        record["checkpoint_position"] = plan["checkpoint_position"]
                        record["hit_position"] = plan["hit_position"]
                        record["checkpoint_node_id"] = plan["node_id"]
                        record["hit_node_id"] = plan["request_node_id"]
                    if (plan["hit_position"] is not None
                            and plan["checkpoint_position"] != plan["hit_position"]):
                        record["position_mismatches"] += 1
                    if plan["request_node_id"] != plan["node_id"]:
                        record["node_mismatches"] += 1
                else:
                    record["position_mismatches"] += 1
                record["slot_pairs"].append(pair)
                key = (id(transfer), host_slot, device_slot)
                snapshots = _SNAPSHOTS.get(key, [])
                expected = list(_state_tensors(transfer, host_slot, device_slot, layer_num))
                if len(snapshots) != len(expected) or _SNAPSHOT_ERROR:
                    record["tensor_mismatches"] += 1
                for name, source, destination in snapshots:
                    record["state_components"].append(name)
                    record["tensor_checks"] += 1
                    if not torch.equal(source.detach().to("cpu"), destination.detach().to("cpu")):
                        record["tensor_mismatches"] += 1
        if _SNAPSHOT_ERROR:
            record["reason"] = "snapshot_error: " + _SNAPSHOT_ERROR
        components = record["state_components"]
        groups = {name.split(".", 1)[0] for name in components}
        record["status"] = (
            "PASS" if record["completed_copies"] > 0 and record["tensor_checks"] > 0
            and record["tensor_mismatches"] == 0 and record["position_mismatches"] == 0
            and record["node_mismatches"] == 0
            and record["checkpoint_position"] is not None
            and record["hit_position"] == record["checkpoint_position"]
            and "recurrent" in groups else "WARN"
        )
    except Exception as exc:
        record["reason"] = repr(exc)
    finally:
        _SNAPSHOTS.clear()
        _SNAPSHOT_PAIRS.clear()
    with _LOCK:
        for key in ("completed_copies", "tensor_checks", "tensor_mismatches", "position_mismatches", "node_mismatches"):
            _COUNTS[key] += int(record[key])
    _emit_restore_record(record)


def _rank() -> int:
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    except Exception:
        pass
    return 0


def _emit_restore_record(record: dict[str, Any]) -> None:
    """Write one short marker in one syscall so concurrent ranks cannot splice it."""
    marker = "SGLANG_MAMBA_HOST_RESTORE "
    payload = marker + json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    encoded = payload.encode("utf-8")
    if len(encoded) > 4096:
        record = dict(record)
        record["slot_pairs"] = record.get("slot_pairs", [])[:2]
        record["state_components"] = sorted(set(record.get("state_components", [])))
        record.pop("layer_mappings", None)
        record["layer_mapping_columns"] = ["model_layer", "device_layer", "host_layer"]
        record["slot_pairs"] = [dict(pair, layer_mappings=[
            [mapping["model_layer"], mapping["device_layer"], mapping["host_layer"]]
            for mapping in pair.get("layer_mappings", [])])
            for pair in record["slot_pairs"]]
        payload = marker + json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        encoded = payload.encode("utf-8")
    if len(encoded) > 4096:
        # Keep the runtime safe and preserve a machine-readable warning.
        minimal = {key: record.get(key) for key in (
            "status", "rank", "completed_copies", "tensor_checks",
            "tensor_mismatches", "position_mismatches", "node_mismatches", "checkpoint_position",
            "hit_position", "checkpoint_node_id", "hit_node_id",
            "host_slot", "device_slot")}
        minimal["status"] = "WARN"
        minimal["reason"] = "restore diagnostic record exceeds atomic write limit"
        encoded = (marker + json.dumps(minimal, sort_keys=True, separators=(",", ":")) + "\n").encode()
    try:
        os.write(1, encoded)
    except Exception:
        # A broken diagnostic stream must not change runtime behavior.
        pass
