"""Prepare and load one CPU-built native SGLang multimodal profile input.

The fixture stores tensors and primitive values only. The runtime loader turns
those values back into the pinned SGLang input classes after safe deserialization.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
from pathlib import Path
from typing import Any

SCHEMA = "sglang-prekv-mm-fixture-v1"
NATIVE_PROCESSOR_PACKAGE = "sglang.srt.multimodal.processors"


def _register_native_processors(import_processors) -> None:
    """Apply the same built-in processor registration as TokenizerManager."""
    import_processors(NATIVE_PROCESSOR_PACKAGE)


def _pad_native_input_ids(input_ids: list[int], mm_inputs) -> list[int]:
    """Apply the Qwen-VL model pad hook used by SGLang's scheduler."""
    # Qwen4ExpForConditionalGeneration inherits this hook from Qwen3VL. The
    # method only checks the language_model_only guard and applies the native
    # multimodal token pattern; it does not need loaded model weights.
    from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration

    return Qwen3VLForConditionalGeneration.pad_input_ids(
        object(), input_ids, mm_inputs
    )


def _cpu_tree(value: Any, torch):
    """Convert native processor fields to weights_only-safe CPU values."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu").contiguous()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item, torch) for item in value)
    if isinstance(value, list):
        return [_cpu_tree(item, torch) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _cpu_tree(item, torch) for key, item in value.items()}
    raise TypeError(f"Unsupported multimodal fixture value: {type(value).__name__}")


def _serialize_mm_inputs(mm_inputs, torch) -> dict:
    items = []
    for item in mm_inputs.mm_items:
        items.append({
            "modality": item.modality.name,
            "hash": item.hash,
            "pad_value": item.pad_value,
            "offsets": _cpu_tree(item.offsets, torch),
            "format": item.format.name,
            "feature": _cpu_tree(item.feature, torch),
            "precomputed_embeddings": _cpu_tree(item.precomputed_embeddings, torch),
            "keep_device_embedding": item.keep_device_embedding,
            "model_specific_data": _cpu_tree(item.model_specific_data, torch),
        })
    fields = (
        "padded_input_ids", "im_token_id", "im_start_id", "im_end_id",
        "slice_start_id", "slice_end_id", "video_token_id", "audio_token_id",
        "audio_start_id", "audio_end_id", "mrope_positions",
        "mrope_position_delta", "vision_position_ids", "media_nums_per_sample",
        "visible_frame_counts",
    )
    return {
        "items": items,
        **{name: _cpu_tree(getattr(mm_inputs, name, None), torch) for name in fields},
    }


def _restore_mm_inputs(payload: dict, torch):
    from sglang.srt.managers.schedule_batch import (
        Modality,
        MultimodalDataItem,
        MultimodalInputFormat,
        MultimodalInputs,
    )

    items = []
    for row in payload["items"]:
        items.append(MultimodalDataItem(
            modality=Modality[row["modality"]],
            hash=row["hash"],
            pad_value=row["pad_value"],
            offsets=[tuple(pair) for pair in row["offsets"]] if row["offsets"] is not None else None,
            format=MultimodalInputFormat[row["format"]],
            feature=row["feature"],
            precomputed_embeddings=row["precomputed_embeddings"],
            keep_device_embedding=row["keep_device_embedding"],
            model_specific_data=row["model_specific_data"],
        ))
    kwargs = {name: payload.get(name) for name in (
        "padded_input_ids", "im_token_id", "im_start_id", "im_end_id",
        "slice_start_id", "slice_end_id", "video_token_id", "audio_token_id",
        "audio_start_id", "audio_end_id", "mrope_positions",
        "mrope_position_delta", "vision_position_ids", "media_nums_per_sample",
        "visible_frame_counts",
    )}
    kwargs["mm_items"] = items
    return MultimodalInputs(**kwargs)


def _media_feature_bytes(mm_inputs) -> int:
    import torch

    total = 0
    for item in mm_inputs.mm_items:
        for value in (item.feature, item.precomputed_embeddings, *item.model_specific_data.values()):
            if isinstance(value, torch.Tensor):
                total += value.numel() * value.element_size()
    return total


def _configure_cpu_prep_env() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("fixture preparation requires CUDA_VISIBLE_DEVICES='' or '-1'")
    # Pin SGLang's independent image-preprocess setting too. Hiding CUDA alone
    # would make an inherited cuda:N value fail before CPU processing starts.
    os.environ["SGLANG_MM_PREPROCESS_DEVICE"] = "cpu"
    # These production-only switches validate a GPU serving topology during
    # ServerArgs resolution. They do not affect Qwen-VL tokenization or image
    # preprocessing, so remove them in this short-lived CPU prep process.
    os.environ.pop("SGLANG_QSA_DCP", None)
    os.environ.pop("SGLANG_MAMBA_COMPACT_STATE", None)


def prepare_profile_multimodal(prepared_cases: Path, target: Path, output_path: Path,
                               *, max_pixels: int = 1048576) -> dict:
    """Run the pinned SGLang Qwen-VL CPU processor on the first prepared case."""
    _configure_cpu_prep_env()
    import torch
    from transformers import AutoConfig, AutoProcessor
    from sglang.srt.managers.schedule_batch import MultimodalInputs
    from sglang.srt.managers.multimodal_processor import (
        get_mm_processor,
        import_processors,
    )
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    from replay_sglang import compact_image_ids

    if torch.cuda.is_available():
        # CUDA may be installed, but this command must not use it.
        if torch.cuda.device_count() != 0:
            raise RuntimeError("fixture preparation requires CUDA_VISIBLE_DEVICES=''")
    case_doc = json.loads(Path(prepared_cases).read_text())
    cases = case_doc.get("cases")
    if case_doc.get("schema") != "sglang-prepared-v1" or not cases:
        raise ValueError("prepared cases file has an unsupported schema or no cases")
    case = cases[0]
    case_id = str(case.get("id", ""))
    ids = case.get("ids")
    media = case.get("media")
    if not isinstance(ids, list) or not ids or not isinstance(media, list):
        raise ValueError("first prepared case must contain token IDs and media")
    if len(media) != 7:
        raise ValueError(f"first prepared case must have 7 images; got {len(media)}")
    if not all(isinstance(item, str) and item.startswith("data:image/") for item in media):
        raise ValueError("first prepared case media must contain image data URLs")
    compact_ids, compact_image_count = compact_image_ids(ids)
    if compact_image_count != len(media):
        raise ValueError("compact token image count differs from prepared media")

    target = Path(target).resolve()
    hf_config = AutoConfig.from_pretrained(str(target), trust_remote_code=True,
                                           local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(target), trust_remote_code=True,
                                              local_files_only=True)
    args = ServerArgs(
        # `auto` with no runtime ModelConfig selects SGLang's registered native
        # QwenVLImageProcessor from the HF architecture. `transformers` forces
        # the generic TransformersAutoMultimodalProcessor instead.
        model_path=str(target), trust_remote_code=True, model_impl="auto",
        device="cpu",
        disable_radix_cache=True,
        mm_feature_transport="cpu", image_processor_backend="pil",
        mm_process_config={"image": {"max_pixels": int(max_pixels)}},
        mm_preprocess_cache_size_mb=0, mm_processor_worker_num=1, mm_io_worker_num=1,
    )
    publish(args, role="tokenizer", hf_config=hf_config)
    # get_mm_processor only searches classes registered by the normal server
    # initialization path. AutoProcessor loading does not populate this map.
    _register_native_processors(import_processors)
    mm_processor = get_mm_processor(hf_config, args, processor, "cpu")
    # The /generate API receives compact image markers plus image_data. The
    # native processor expands those markers into the rendered image spans.
    prompt = processor.tokenizer.decode(compact_ids, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)

    class Request:
        rid = "prekv-mm-fixture"
        video_data = None
        audio_data = None

    try:
        output = asyncio.run(mm_processor.process_mm_data_async(
            image_data=media, audio_data=None, video_data=None,
            input_text=prompt, request_obj=Request(),
        ))
    finally:
        mm_processor.shutdown()
    native_ids = list(output.input_ids or [])
    if native_ids != ids:
        raise RuntimeError(
            f"native multimodal processor changed token IDs: expected {len(ids)}, got {len(native_ids)}"
        )
    mm_inputs = MultimodalInputs.from_processor_output(output)
    padded_ids = mm_inputs.padded_input_ids
    if padded_ids is None:
        # TokenizerManager's processor output does not contain padded IDs for
        # every architecture. The scheduler applies the model's pad hook after
        # from_processor_output; mirror that step before saving the fixture.
        padded_ids = _pad_native_input_ids(native_ids, mm_inputs)
        mm_inputs.padded_input_ids = padded_ids
    if not isinstance(padded_ids, list) or len(padded_ids) != len(ids):
        raise RuntimeError("native processor did not return padded prompt IDs")
    image_items = [item for item in mm_inputs.mm_items if item.is_image()]
    if len(image_items) != 7:
        raise RuntimeError(f"native processor returned {len(image_items)} image items, expected 7")
    if not any(start < 2017 for item in image_items for start, _ in (item.offsets or [])):
        raise RuntimeError("no native image item starts in the first 2017 prompt tokens")
    if len(padded_ids) < 2017:
        raise RuntimeError("first prompt is shorter than the active profile chunk")

    payload = {
        "schema": SCHEMA,
        "case_id": case_id,
        "image_count": len(image_items),
        "input_ids": torch.tensor(padded_ids, dtype=torch.int64, device="cpu"),
        "mm_inputs": _serialize_mm_inputs(mm_inputs, torch),
        "prompt_tokens": len(padded_ids),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    receipt = {
        "schema": SCHEMA,
        "case_id": case_id,
        "image_count": len(image_items),
        "prompt_tokens": len(padded_ids),
        "feature_bytes": _media_feature_bytes(mm_inputs),
        "fixture": str(output_path),
    }
    return receipt


def load_profile_multimodal(path: str | Path, prefix_offset: int,
                            chunk_tokens: int) -> dict:
    """Load a safe fixture and reconstruct one shifted native request input."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("multimodal profile fixture schema is invalid")
    ids = payload.get("input_ids")
    if not isinstance(ids, torch.Tensor) or ids.device.type != "cpu" or ids.dtype != torch.int64:
        raise ValueError("fixture input_ids must be a CPU int64 tensor")
    if chunk_tokens <= 0 or ids.numel() < chunk_tokens:
        raise ValueError("fixture does not cover the requested profile chunk")
    mm_inputs = _restore_mm_inputs(payload["mm_inputs"], torch)
    image_items = [item for item in mm_inputs.mm_items if item.is_image()]
    if len(image_items) != 7:
        raise ValueError("fixture must reconstruct exactly seven image items")
    for item in mm_inputs.mm_items:
        if item.offsets is not None:
            item.offsets = [(start + prefix_offset, end + prefix_offset)
                            for start, end in item.offsets]
    if not any(start < prefix_offset + chunk_tokens
               for item in image_items for start, _ in (item.offsets or [])):
        raise ValueError("no image item overlaps the active profile chunk")
    mrope = mm_inputs.mrope_positions
    if mrope is not None:
        # The fixture starts at the beginning of the real prompt, but the
        # profile places that chunk after a synthetic cached prefix. Shift all
        # rotary axes by the same amount to preserve their relative layout.
        mrope = (mrope[..., :chunk_tokens] + prefix_offset).contiguous()
        mm_inputs.mrope_positions = mrope
    input_ids = ids[:chunk_tokens].contiguous()
    receipt = {
        "case_id": payload["case_id"],
        "image_count": payload["image_count"],
        "prompt_tokens": payload["prompt_tokens"],
        "feature_bytes": _media_feature_bytes(mm_inputs),
    }
    return {"input_ids": input_ids, "mm_inputs": mm_inputs,
            "mrope_positions": mrope, "receipt": receipt}


def clear_profile_multimodal_cache() -> None:
    """Clear SGLang's actual multimodal embedding cache and Python references."""
    try:
        from sglang.srt.managers import mm_schedule

        cache = mm_schedule.embedding_cache
        if cache is not None:
            cache.clear()
    except ImportError:
        # CPU fixture preparation does not initialize the scheduler cache.
        pass
    gc.collect()


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="run CPU native MM processing and save a fixture")
    prep.add_argument("--prepared-cases", type=Path, required=True)
    prep.add_argument("--target", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--max-pixels", type=int, default=1048576)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare_profile_multimodal(
            args.prepared_cases, args.target, args.output,
            max_pixels=args.max_pixels,
        ), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
