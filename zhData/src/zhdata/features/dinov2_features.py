"""DINOv2 image feature extraction for zhData candidate images."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile

from zhdata.utils.io import ensure_dir, ensure_parent, read_jsonl, write_json
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT, image_abs_path

ImageFile.LOAD_TRUNCATED_IMAGES = True


def import_torch_and_transformers() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:
        raise SystemExit(
            "Missing dependencies for DINOv2 extraction. Install torch, transformers, pillow, and numpy in this environment."
        ) from exc
    return torch, AutoImageProcessor, AutoModel


def record_key(record: Mapping[str, Any]) -> str:
    return str(record.get("original_id") or record.get("image_rel") or record.get("id") or "")


def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def iter_records(input_path: str, limit: int = 0) -> Iterator[dict[str, Any]]:
    seen = 0
    for record in read_jsonl(input_path):
        if limit and seen >= limit:
            break
        yield record
        seen += 1


def iter_records_after(input_path: str, *, skip: int, limit: int = 0) -> Iterator[dict[str, Any]]:
    yielded = 0
    for index, record in enumerate(read_jsonl(input_path)):
        if index < skip:
            continue
        if limit and yielded >= limit:
            break
        yield record
        yielded += 1


def batched(records: Iterator[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for record in records:
        batch.append(record)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def existing_feature_files(output_dir: str) -> list[str]:
    if not os.path.isdir(output_dir):
        return []
    return sorted(
        os.path.join(output_dir, name)
        for name in os.listdir(output_dir)
        if name.startswith("features_") and name.endswith(".npz")
    )


def prepare_output_dir(args: argparse.Namespace, manifest_path: str) -> tuple[int, int, str]:
    ensure_dir(args.output_dir)
    files = existing_feature_files(args.output_dir)
    if args.overwrite:
        for path in files:
            os.remove(path)
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
        return 0, 0, "w"

    if args.resume:
        existing_count = 0
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8-sig") as handle:
                existing_count = sum(1 for line in handle if line.strip())
        next_chunk = len(files)
        return existing_count, next_chunk, "a"

    if files or os.path.exists(manifest_path):
        raise SystemExit(
            f"Output directory already contains feature artifacts: {args.output_dir}. "
            "Use --resume to continue or --overwrite to replace them."
        )
    return 0, 0, "w"


def save_chunk(
    *,
    output_dir: str,
    chunk_index: int,
    features: list[np.ndarray],
    records: list[Mapping[str, Any]],
) -> str:
    ensure_dir(output_dir)
    path = os.path.join(output_dir, f"features_{chunk_index:05d}.npz")
    matrix = np.stack(features).astype("float32") if features else np.zeros((0, 0), dtype="float32")
    keys = np.array([record_key(record) for record in records], dtype=object)
    image_rels = np.array([str(record.get("image_rel") or "") for record in records], dtype=object)
    ids = np.array([int(record.get("id") or -1) for record in records], dtype=np.int64)
    np.savez_compressed(path, features=matrix, keys=keys, image_rels=image_rels, ids=ids)
    return path


def extract_features(args: argparse.Namespace) -> dict[str, Any]:
    torch, AutoImageProcessor, AutoModel = import_torch_and_transformers()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    manifest_path = os.path.join(args.output_dir, "manifest.jsonl")
    summary_path = args.summary_json or os.path.join(args.output_dir, "summary.json")
    resume_offset, chunk_index, manifest_mode = prepare_output_dir(args, manifest_path)
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)
    model.eval()

    chunk_features: list[np.ndarray] = []
    chunk_records: list[Mapping[str, Any]] = []
    processed = resume_offset
    new_processed = 0
    skipped_missing = 0
    skipped_error = 0
    chunk_files: list[str] = []
    started = time.time()

    ensure_parent(manifest_path)
    with open(manifest_path, manifest_mode, encoding="utf-8") as manifest:
        for batch_records in batched(iter_records_after(args.input, skip=resume_offset, limit=args.limit), args.batch_size):
            valid_records: list[dict[str, Any]] = []
            images: list[Image.Image] = []
            for record in batch_records:
                image_rel = str(record.get("image_rel") or "")
                image_path = image_abs_path(args.dataset_root, image_rel)
                if not os.path.exists(image_path):
                    skipped_missing += 1
                    if not args.skip_missing:
                        raise FileNotFoundError(image_path)
                    continue
                try:
                    images.append(load_rgb(image_path))
                    valid_records.append(record)
                except Exception:
                    skipped_error += 1
                    if not args.skip_bad_images:
                        raise

            if not valid_records:
                continue

            with torch.inference_mode():
                inputs = processor(images=images, return_tensors="pt").to(device)
                outputs = model(**inputs)
                feats = outputs.last_hidden_state[:, 0, :]
                feats = torch.nn.functional.normalize(feats, dim=1)
                batch_features = feats.detach().cpu().numpy().astype("float32")

            for record, feature in zip(valid_records, batch_features):
                chunk_features.append(feature)
                chunk_records.append(record)
                processed += 1
                new_processed += 1
                manifest.write(json.dumps({
                    "index": processed - 1,
                    "key": record_key(record),
                    "id": record.get("id"),
                    "original_id": record.get("original_id"),
                    "image_rel": record.get("image_rel"),
                }, ensure_ascii=False) + "\n")

                if len(chunk_features) >= args.chunk_size:
                    chunk_path = save_chunk(
                        output_dir=args.output_dir,
                        chunk_index=chunk_index,
                        features=chunk_features,
                        records=chunk_records,
                    )
                    chunk_files.append(chunk_path)
                    print(f"Saved chunk {chunk_index}: {len(chunk_records)} images -> {chunk_path}", flush=True)
                    chunk_index += 1
                    chunk_features = []
                    chunk_records = []

            if args.log_every and new_processed and new_processed % args.log_every < args.batch_size:
                elapsed = max(time.time() - started, 1.0)
                print(f"Processed {processed} total images, {new_processed / elapsed:.2f} new img/s", flush=True)

    if chunk_features:
        chunk_path = save_chunk(
            output_dir=args.output_dir,
            chunk_index=chunk_index,
            features=chunk_features,
            records=chunk_records,
        )
        chunk_files.append(chunk_path)
        print(f"Saved chunk {chunk_index}: {len(chunk_records)} images -> {chunk_path}", flush=True)

    summary = {
        "input": args.input,
        "dataset_root": args.dataset_root,
        "output_dir": args.output_dir,
        "model": args.model,
        "device": device,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "limit": args.limit,
        "resume": args.resume,
        "resume_offset": resume_offset,
        "processed_images": processed,
        "new_processed_images": new_processed,
        "skipped_missing": skipped_missing,
        "skipped_error": skipped_error,
        "chunk_files": [str(Path(path)) for path in chunk_files],
        "manifest": manifest_path,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    write_json(summary, summary_path)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_input = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "image_traffic_evidence.jsonl")
    default_output_dir = os.path.join(LOCAL_OUTPUTS_ROOT, "features", "dinov2")
    parser = argparse.ArgumentParser(description="Extract DINOv2 CLS embeddings for zhData candidate images.")
    parser.add_argument("--input", default=default_input)
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output-dir", default=default_output_dir)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--model", default="facebook/dinov2-base")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument("--num-workers", type=int, default=0, help="Reserved for compatibility; PIL loading is synchronous in v1.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--skip-bad-images", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Append after existing manifest/chunks and skip already processed input records.")
    parser.add_argument("--overwrite", action="store_true", help="Delete existing feature chunks in output-dir before extraction.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = extract_features(args)
    print(json.dumps({
        "processed_images": summary["processed_images"],
        "new_processed_images": summary["new_processed_images"],
        "skipped_missing": summary["skipped_missing"],
        "skipped_error": summary["skipped_error"],
        "output_dir": summary["output_dir"],
        "summary_json": args.summary_json or os.path.join(args.output_dir, "summary.json"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
