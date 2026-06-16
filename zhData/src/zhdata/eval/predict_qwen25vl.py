"""Run Qwen2.5-VL predictions for zhData held-out eval records."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from zhdata.utils.io import ensure_parent, read_json_or_jsonl


def resolve_dtype(name: str):
    import torch

    if name == "auto":
        return "auto"
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def resolve_device_map(value: str):
    text = str(value or "").strip().lower()
    if text == "auto":
        return "auto"
    if text == "cpu":
        return {"": "cpu"}
    if text.startswith("cuda:"):
        return {"": int(text.split(":", 1)[1])}
    return value


def load_model_and_processor(args: argparse.Namespace):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=resolve_dtype(args.torch_dtype),
        device_map=resolve_device_map(args.device_map),
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)

    processor_kwargs: dict[str, Any] = {"max_pixels": args.max_pixels}
    if args.min_pixels is not None:
        processor_kwargs["min_pixels"] = args.min_pixels
    processor = AutoProcessor.from_pretrained(args.model, **processor_kwargs)
    if hasattr(processor, "image_processor"):
        if hasattr(processor.image_processor, "max_pixels"):
            processor.image_processor.max_pixels = args.max_pixels
        if args.min_pixels is not None and hasattr(processor.image_processor, "min_pixels"):
            processor.image_processor.min_pixels = args.min_pixels
    model.eval()
    torch.set_grad_enabled(False)
    return model, processor


def format_instruction(record: Mapping[str, Any], mode: str) -> str:
    if mode == "none":
        return ""
    task = str(record.get("task") or "").lower()
    answer_type = str(record.get("answer_type") or "").lower()
    if task == "counting" or answer_type == "count":
        return "Answer with a single integer only."
    if task == "localization" or answer_type == "bbox":
        return "Answer only with bounding box coordinates in [x1, y1, x2, y2] format. If the target is absent, answer: no object."
    if mode == "count_loc":
        return ""
    if answer_type == "yesno":
        return "Answer only yes or no."
    return ""


def predict_one(model, processor, image_path: str, question: str, args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from PIL import Image

    started_at = time.perf_counter()
    load_started_at = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    image_size = image.size
    load_time_s = time.perf_counter() - load_started_at

    messages = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]})
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    preprocess_started_at = time.perf_counter()
    inputs = processor(text=[text_prompt], images=[image], padding=True, return_tensors="pt")
    preprocess_time_s = time.perf_counter() - preprocess_started_at
    input_device = next(model.parameters()).device
    transfer_started_at = time.perf_counter()
    inputs = inputs.to(input_device)
    transfer_time_s = time.perf_counter() - transfer_started_at

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
    }
    if args.do_sample:
        generation_kwargs["temperature"] = max(args.temperature, 1e-6)
    generate_started_at = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generation_kwargs)
    generate_time_s = time.perf_counter() - generate_started_at
    generated_ids = [output[len(input_ids) :] for input_ids, output in zip(inputs.input_ids, output_ids)]
    prediction = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]

    return {
        "prediction": prediction.strip(),
        "sample_time_s": time.perf_counter() - started_at,
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "image_load_time_s": load_time_s,
        "preprocess_time_s": preprocess_time_s,
        "transfer_time_s": transfer_time_s,
        "generate_time_s": generate_time_s,
        "input_tokens": int(inputs.input_ids.shape[-1]),
        "generated_tokens": int(generated_ids[0].shape[-1]) if generated_ids else 0,
    }


def iter_limited(path: str, limit: int | None) -> Iterable[dict[str, Any]]:
    for index, record in enumerate(read_json_or_jsonl(path)):
        if limit is not None and index >= limit:
            break
        yield dict(record)


def completed_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    completed: set[str] = set()
    for record in read_json_or_jsonl(path):
        sample_id = record.get("id")
        if sample_id is not None:
            completed.add(str(sample_id))
    return completed


def open_output(path: str, resume: bool):
    ensure_parent(path)
    return open(path, "a" if resume else "w", encoding="utf-8", buffering=1)


def run_prediction(args: argparse.Namespace) -> dict[str, Any]:
    model, processor = load_model_and_processor(args)
    model_label = args.model_label or ("zhdata_adapter" if args.adapter else "base")
    completed = completed_ids(args.output) if args.resume else set()
    progress_every = max(1, int(args.progress_every or 1))
    total_written = 0
    skipped = 0
    started_at = time.time()
    print(
        f"Starting prediction: model_label={model_label}, eval_jsonl={args.eval_jsonl}, "
        f"output={args.output}, limit={args.limit}, resume={args.resume}, completed={len(completed)}",
        flush=True,
    )
    handle = open_output(args.output, resume=args.resume)
    try:
        for index, record in enumerate(iter_limited(args.eval_jsonl, args.limit), start=1):
            sample_id = str(record.get("id", index))
            if sample_id in completed:
                skipped += 1
                continue
            image_path = str(record.get("image") or "")
            if not os.path.exists(image_path):
                message = f"Missing image for sample {record.get('id')}: {image_path}"
                if args.skip_missing_images:
                    print(f"Warning: {message}; skipped.", flush=True)
                    continue
                raise FileNotFoundError(message)
            if total_written == 0 or (total_written + 1) % progress_every == 0:
                print(f"Predicting index={index}, written={total_written}, id={sample_id}, image={image_path}", flush=True)
            question = str(record.get("question") or "")
            instruction = format_instruction(record, args.task_format_instruction)
            if instruction:
                question = f"{question}\n\n{instruction}"
            prediction_info = predict_one(model, processor, image_path, question, args)
            item = dict(record)
            item.update(
                {
                    "prediction": prediction_info["prediction"],
                    "sample_time_s": prediction_info["sample_time_s"],
                    "image_width": prediction_info["image_width"],
                    "image_height": prediction_info["image_height"],
                    "image_load_time_s": prediction_info["image_load_time_s"],
                    "preprocess_time_s": prediction_info["preprocess_time_s"],
                    "transfer_time_s": prediction_info["transfer_time_s"],
                    "generate_time_s": prediction_info["generate_time_s"],
                    "input_tokens": prediction_info["input_tokens"],
                    "generated_tokens": prediction_info["generated_tokens"],
                    "model_label": model_label,
                    "model_path": args.model,
                    "adapter_path": args.adapter,
                }
            )
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            total_written += 1
            if total_written == 1 or total_written % progress_every == 0:
                elapsed = time.time() - started_at
                print(
                    f"Predicted written={total_written}, source_index={index}, id={sample_id}, "
                    f"sample_time={prediction_info['sample_time_s']:.2f}s, avg_time={elapsed / max(1, total_written):.2f}s, "
                    f"generated_tokens={prediction_info['generated_tokens']}",
                    flush=True,
                )
    finally:
        handle.close()
    summary = {
        "eval_jsonl": args.eval_jsonl,
        "output": args.output,
        "model": args.model,
        "adapter": args.adapter,
        "model_label": model_label,
        "written": total_written,
        "skipped": skipped,
        "elapsed_s": time.time() - started_at,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict zhData eval answers with Qwen2.5-VL.")
    parser.add_argument("--eval-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--model-label", default=None)
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-missing-images", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--system-prompt", default="You are a helpful assistant.")
    parser.add_argument("--task-format-instruction", default="auto", choices=["none", "auto", "count_loc"])
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_prediction(args)


if __name__ == "__main__":
    main()
