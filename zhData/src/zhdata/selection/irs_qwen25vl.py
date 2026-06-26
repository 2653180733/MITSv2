"""Compute PreSel-style IRS task importance with Qwen2.5-VL.

IRS is computed from two answer losses:

    L_full = CE(answer | image, question)
    L_img  = CE(answer | image only)
    IRS    = L_full / L_img

The output task weights follow PreSel:

    w(t) = softmax(-mean_irs(t) / T), T = 1 / sqrt(num_tasks)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text

TASKS = ("background", "recognition", "counting", "localization", "reasoning")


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


def build_prompt(processor, question: str, mode: str) -> str:
    if mode == "full":
        text = question
    elif mode == "image_only":
        text = "Answer the question about the image."
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def answer_loss(model, processor, image, question: str, answer: str, mode: str) -> tuple[float, int]:
    import torch

    prompt = build_prompt(processor, question, mode)
    full_text = f"{prompt}{answer}"
    prompt_inputs = processor(text=[prompt], images=[image], padding=True, return_tensors="pt")
    full_inputs = processor(text=[full_text], images=[image], padding=True, return_tensors="pt")
    input_device = next(model.parameters()).device
    full_inputs = full_inputs.to(input_device)
    prompt_len = int(prompt_inputs.input_ids.shape[-1])
    labels = full_inputs.input_ids.clone()
    labels[:, :prompt_len] = -100
    labels[labels == processor.tokenizer.pad_token_id] = -100
    answer_tokens = int((labels != -100).sum().item())
    if answer_tokens <= 0:
        return float("nan"), 0
    with torch.inference_mode():
        outputs = model(**full_inputs, labels=labels)
    return float(outputs.loss.detach().float().cpu().item()), answer_tokens


def completed_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    done: set[str] = set()
    for record in read_jsonl(path):
        sample_id = record.get("id")
        if sample_id is not None:
            done.add(str(sample_id))
    return done


def valid_record(record: Mapping[str, Any]) -> bool:
    has_image = bool(record.get("image") or record.get("selected_image_rel") or record.get("image_rel"))
    return bool(record.get("id")) and has_image and bool(record.get("question")) and bool(record.get("answer"))


def image_path(record: Mapping[str, Any], autodl_image_root: str) -> str:
    direct = str(record.get("image") or "")
    if direct:
        return direct
    image_rel = str(record.get("selected_image_rel") or record.get("image_rel") or "")
    return os.path.join(autodl_image_root, image_rel).replace("\\", "/")


def iter_records(args: argparse.Namespace):
    for index, record in enumerate(read_jsonl(args.input), start=1):
        if args.limit and index > args.limit:
            break
        yield index, dict(record)


def compute_irs(args: argparse.Namespace) -> dict[str, Any]:
    from PIL import Image

    model, processor = load_model_and_processor(args)
    done = completed_ids(args.output) if args.resume else set()
    ensure_parent(args.output)
    mode = "a" if args.resume else "w"
    started_at = time.time()
    written = 0
    skipped = 0
    with open(args.output, mode, encoding="utf-8", buffering=1) as handle:
        for source_index, record in iter_records(args):
            sample_id = str(record.get("id") or source_index)
            if sample_id in done:
                skipped += 1
                continue
            if not valid_record(record):
                skipped += 1
                continue
            path = image_path(record, args.autodl_image_root)
            if not os.path.exists(path):
                if args.skip_missing_images:
                    skipped += 1
                    continue
                raise FileNotFoundError(f"Missing image for {sample_id}: {path}")
            image = Image.open(path).convert("RGB")
            question = str(record["question"]).strip()
            answer = str(record["answer"]).strip()
            full_loss, full_tokens = answer_loss(model, processor, image, question, answer, mode="full")
            image_loss, image_tokens = answer_loss(model, processor, image, question, answer, mode="image_only")
            irs = full_loss / max(image_loss, 1e-8) if math.isfinite(full_loss) and math.isfinite(image_loss) else float("nan")
            item = {
                "id": sample_id,
                "source_index": source_index,
                "task": record.get("task"),
                "scene": record.get("scene"),
                "image": path,
                "question": question,
                "answer": answer,
                "loss_full": full_loss,
                "loss_image_only": image_loss,
                "irs": irs,
                "answer_tokens_full": full_tokens,
                "answer_tokens_image_only": image_tokens,
                "model": args.model,
                "adapter": args.adapter,
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
            if written == 1 or written % args.progress_every == 0:
                elapsed = time.time() - started_at
                print(
                    f"IRS written={written}, source_index={source_index}, id={sample_id}, "
                    f"task={record.get('task')}, irs={irs:.6f}, avg_time={elapsed / max(written, 1):.2f}s",
                    flush=True,
                )

    summary = summarize_irs(args)
    summary["written_this_run"] = written
    summary["skipped_this_run"] = skipped
    summary["elapsed_s"] = time.time() - started_at
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def softmax_negative(values: Mapping[str, float], temperature: float) -> dict[str, float]:
    logits = {task: -float(value) / max(temperature, 1e-8) for task, value in values.items()}
    max_logit = max(logits.values()) if logits else 0.0
    exps = {task: math.exp(value - max_logit) for task, value in logits.items()}
    total = sum(exps.values())
    return {task: value / total for task, value in exps.items()} if total > 0 else {}


def summarize_irs(args: argparse.Namespace) -> dict[str, Any]:
    by_task: dict[str, list[float]] = defaultdict(list)
    task_counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()
    total = 0
    for record in read_jsonl(args.output):
        task = str(record.get("task") or "unknown")
        irs = record.get("irs")
        if isinstance(irs, (int, float)) and math.isfinite(float(irs)) and task in TASKS:
            by_task[task].append(float(irs))
            task_counts[task] += 1
            scene_counts[str(record.get("scene") or "unknown")] += 1
            total += 1
    mean_irs = {task: mean(by_task[task]) for task in TASKS if by_task.get(task)}
    temperature = args.temperature if args.temperature is not None else 1 / math.sqrt(max(len(mean_irs), 1))
    weights = softmax_negative(mean_irs, temperature)
    return {
        "method": "presel_irs_qwen25vl",
        "input": args.input,
        "output": args.output,
        "model": args.model,
        "adapter": args.adapter,
        "records_scored": total,
        "temperature": temperature,
        "mean_irs": mean_irs,
        "task_weights": weights,
        "task_counts": dict(sorted(task_counts.items())),
        "scene_counts": dict(sorted(scene_counts.items())),
    }


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# PreSel-Traffic IRS Task Importance",
        "",
        f"- Records scored: {summary.get('records_scored', 0)}",
        f"- Model: {summary.get('model')}",
        f"- Adapter: {summary.get('adapter')}",
        f"- Temperature: {summary.get('temperature')}",
        "",
        "## Task Weights",
        "",
        "| Task | Mean IRS | Weight | Count |",
        "|---|---:|---:|---:|",
    ]
    mean_irs = summary.get("mean_irs", {})
    weights = summary.get("task_weights", {})
    counts = summary.get("task_counts", {})
    for task in TASKS:
        lines.append(f"| {task} | {float(mean_irs.get(task, 0.0)):.6f} | {float(weights.get(task, 0.0)):.6f} | {int(counts.get(task, 0))} |")
    write_text(lines, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute PreSel IRS task weights with Qwen2.5-VL.")
    parser.add_argument("--input", required=True, help="Flat reference JSONL, not grouped ShareGPT JSON.")
    parser.add_argument("--output", required=True, help="Per-QA IRS JSONL output.")
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--summary-md", required=True)
    parser.add_argument("--model", default="/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--autodl-image-root", default="/root/autodl-tmp/data/dataset/images")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-missing-images", action="store_true")
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    compute_irs(parse_args(argv))


if __name__ == "__main__":
    main()
