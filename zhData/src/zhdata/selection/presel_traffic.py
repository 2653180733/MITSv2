"""PreSel-style traffic core selection and MITS-style dataset export.

This module keeps the final paper path separate from the earlier auto3
refinement experiments. It builds an eval-clean traffic candidate pool, a
stratified reference set, a PreSel-style visual coreset, and ShareGPT data that
preserves MITS-style caption + QA conversations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.eval.exclusion import build_eval_excluder, is_eval_excluded
from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_jsonl, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT, image_abs_path

TASKS = ("background", "recognition", "counting", "localization", "reasoning")
TASK_ORDER = {task: index for index, task in enumerate(TASKS)}
DEFAULT_TASK_WEIGHTS = {task: 1.0 / len(TASKS) for task in TASKS}
CAPTION_QUESTION = "Describe the traffic scene in the image."


def normalize_key(value: Any) -> str:
    text = str(value or "").replace("\\", "/").strip()
    text = re.sub(r"/+", "/", text)
    return text.rstrip("/")


def image_key(record: Mapping[str, Any]) -> str:
    return normalize_key(record.get("original_id") or record.get("image_rel") or record.get("selected_image_key"))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += float(a) * float(b)
        left_norm += float(a) * float(a)
        right_norm += float(b) * float(b)
    denom = math.sqrt(left_norm) * math.sqrt(right_norm)
    return dot / denom if denom > 0 else 0.0


def parse_bboxes(value: Any) -> list[list[float]]:
    if isinstance(value, list):
        boxes: list[list[float]] = []
        for item in value:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 4:
                try:
                    boxes.append(sanitize_box([float(item[index]) for index in range(4)]))
                except (TypeError, ValueError):
                    continue
        return boxes
    if value is None:
        return []
    text = str(value)
    boxes = []
    pattern = re.compile(
        r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
        r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]"
    )
    for match in pattern.finditer(text):
        boxes.append(sanitize_box([float(match.group(index)) for index in range(1, 5)]))
    return boxes


def sanitize_box(box: Sequence[float]) -> list[float]:
    x1, y1, x2, y2 = [float(value) for value in box[:4]]
    left, right = sorted([x1, x2])
    top, bottom = sorted([y1, y2])
    return [left, top, right, bottom]


def valid_normalized_bbox(box: Sequence[float]) -> bool:
    x1, y1, x2, y2 = sanitize_box(box)
    return 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0


def bbox_to_absolute(box: Sequence[float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = sanitize_box(box)
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        return [
            int(round(x1 * width)),
            int(round(y1 * height)),
            int(round(x2 * width)),
            int(round(y2 * height)),
        ]
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def format_absolute_bboxes(boxes: Sequence[Sequence[float]], width: int, height: int) -> str:
    formatted = []
    for box in boxes:
        abs_box = bbox_to_absolute(box, width=width, height=height)
        formatted.append(f"[{abs_box[0]}, {abs_box[1]}, {abs_box[2]}, {abs_box[3]}]")
    return "; ".join(formatted)


def load_image_sizes(path: str | None) -> dict[str, tuple[int, int]]:
    if not path or not os.path.exists(path):
        return {}
    sizes: dict[str, tuple[int, int]] = {}
    for record in read_jsonl(path):
        key = image_key(record)
        width = safe_int(record.get("width") or record.get("image_width"))
        height = safe_int(record.get("height") or record.get("image_height"))
        if key and width > 0 and height > 0:
            sizes[key] = (width, height)
    return sizes


def try_image_size(dataset_root: str, image_rel: str) -> tuple[int, int] | None:
    try:
        from PIL import Image
    except Exception:
        return None
    path = image_abs_path(dataset_root, image_rel)
    if not os.path.exists(path):
        return None
    try:
        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except Exception:
        return None


def get_image_size(record: Mapping[str, Any], dataset_root: str, size_map: Mapping[str, tuple[int, int]]) -> tuple[int, int] | None:
    key = image_key(record)
    if key in size_map:
        return size_map[key]
    width = safe_int(record.get("width") or record.get("image_width"))
    height = safe_int(record.get("height") or record.get("image_height"))
    if width > 0 and height > 0:
        return width, height
    image_rel = str(record.get("image_rel") or record.get("selected_image_rel") or "")
    return try_image_size(dataset_root, image_rel)


def valid_qa(record: Mapping[str, Any]) -> bool:
    task = str(record.get("task") or "")
    question = str(record.get("question") or "").strip()
    answer = str(record.get("answer") or "").strip()
    if task not in TASKS or not question or not answer:
        return False
    if task == "localization":
        boxes = parse_bboxes(record.get("bboxes") or answer)
        if boxes and not all(valid_normalized_bbox(box) or max(abs(v) for v in box[:4]) > 1.5 for box in boxes):
            return False
    return True


def load_caption_map(path: str | None) -> dict[str, str]:
    if not path or not os.path.exists(path):
        return {}
    captions: dict[str, str] = {}
    for record in read_jsonl(path):
        key = image_key(record)
        caption = (
            record.get("optimized_caption")
            or record.get("optimizedcaption")
            or record.get("caption")
            or record.get("base_caption")
            or record.get("basecaption")
        )
        if key and str(caption or "").strip():
            captions[key] = str(caption).strip()
    return captions


def caption_from_json_path(json_path: str) -> str:
    if not json_path or not os.path.exists(json_path):
        return ""
    try:
        with open(json_path, "r", encoding="utf-8-sig") as handle:
            item = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return ""
    for field in ("optimizedcaption", "basecaption"):
        turns = item.get(field)
        if not isinstance(turns, list):
            continue
        for turn in reversed(turns):
            if not isinstance(turn, Mapping):
                continue
            value = str(turn.get("value") or "").strip()
            source = str(turn.get("from") or "").lower()
            if value and source not in {"basecaption", "optimizedcaption"} and "describe this image" not in value.lower():
                return value.replace("<image>", "").strip()
    return ""


def group_qa_records(records: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = image_key(record)
        if key and valid_qa(record):
            groups[key].append(dict(record))
    return groups


def group_qa_records_for_keys(records: Iterable[Mapping[str, Any]], allowed_keys: set[str]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = image_key(record)
        if key in allowed_keys and valid_qa(record):
            groups[key].append(dict(record))
    return groups


def task_tags(records: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted({str(record.get("task") or "") for record in records if str(record.get("task") or "") in TASKS})


def build_candidate_pool(args: argparse.Namespace) -> dict[str, Any]:
    excluder = build_eval_excluder(args.exclude_jsonl or [], args.dataset_root)
    captions = load_caption_map(args.caption_input)
    groups = group_qa_records(read_jsonl(args.qa_input))
    records: list[dict[str, Any]] = []
    skipped_eval = 0
    skipped_missing_image = 0
    skipped_empty = 0

    for key, qa_items in groups.items():
        first = qa_items[0]
        if is_eval_excluded(first, excluder, args.dataset_root):
            skipped_eval += 1
            continue
        image_rel = str(first.get("image_rel") or "")
        if args.require_images and not os.path.exists(image_abs_path(args.dataset_root, image_rel)):
            skipped_missing_image += 1
            continue
        caption = captions.get(key, "")
        if not caption and args.backfill_captions_from_json:
            caption = caption_from_json_path(str(first.get("json_path") or ""))
        if not qa_items and not caption:
            skipped_empty += 1
            continue
        task_counts = Counter(str(item.get("task") or "unknown") for item in qa_items)
        bbox_count = sum(safe_int(item.get("bbox_count")) for item in qa_items)
        record = {
            "image_key": key,
            "original_id": first.get("original_id"),
            "image_rel": image_rel,
            "json_path": first.get("json_path"),
            "scene": first.get("scene"),
            "shard": first.get("shard"),
            "road_type": first.get("road_type"),
            "weather_type": first.get("weather_type"),
            "time_type": first.get("time_type"),
            "positive_labels": first.get("positive_labels") or [],
            "object_classes": sorted({obj for item in qa_items for obj in item.get("object_classes", []) if obj != "unknown"}),
            "task_tags": task_tags(qa_items),
            "qa_count": len(qa_items),
            "caption_available": bool(caption),
            "optimized_caption": caption,
            "task_counts": dict(sorted(task_counts.items())),
            "bbox_count": bbox_count,
            "localization_positive_qa": sum(1 for item in qa_items if item.get("task") == "localization" and safe_int(item.get("bbox_count")) > 0),
            "counting_zero_qa": sum(1 for item in qa_items if item.get("task") == "counting" and item.get("count_bin") == "0"),
        }
        records.append(record)

    write_jsonl(records, args.output)
    summary = summarize_candidate_pool(records, args, skipped_eval, skipped_missing_image, skipped_empty)
    write_json(summary, args.summary_json)
    write_candidate_summary_md(summary, args.summary_md)
    return summary


def summarize_candidate_pool(
    records: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    skipped_eval: int,
    skipped_missing_image: int,
    skipped_empty: int,
) -> dict[str, Any]:
    task_counter: Counter[str] = Counter()
    scene_counter: Counter[str] = Counter()
    for record in records:
        scene_counter[str(record.get("scene") or "unknown")] += 1
        for task, count in (record.get("task_counts") or {}).items():
            task_counter[str(task)] += int(count)
    return {
        "qa_input": args.qa_input,
        "caption_input": args.caption_input,
        "output": args.output,
        "candidate_images": len(records),
        "candidate_qa": sum(safe_int(record.get("qa_count")) for record in records),
        "caption_available_images": sum(1 for record in records if record.get("caption_available")),
        "skipped_eval_images": skipped_eval,
        "skipped_missing_image": skipped_missing_image,
        "skipped_empty": skipped_empty,
        "task_counts": dict(sorted(task_counter.items())),
        "scene_counts": dict(sorted(scene_counter.items())),
    }


def write_candidate_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# PreSel-Traffic Candidate Pool Summary",
        "",
        f"- Candidate images: {summary['candidate_images']}",
        f"- Candidate QA: {summary['candidate_qa']}",
        f"- Caption-available images: {summary['caption_available_images']}",
        f"- Skipped eval images: {summary['skipped_eval_images']}",
        f"- Skipped missing images: {summary['skipped_missing_image']}",
        "",
        "## Task Counts",
        "",
        "| Task | Count |",
        "|---|---:|",
    ]
    for task, count in summary.get("task_counts", {}).items():
        lines.append(f"| {task} | {count} |")
    write_text(lines, path)


def build_reference_set(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    candidates = [dict(record) for record in read_jsonl(args.candidate_input)]
    by_scene_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in candidates:
        scene = str(record.get("scene") or "unknown")
        tags = record.get("task_tags") or []
        for task in tags:
            if task in TASKS:
                by_scene_task[(scene, task)].append(record)

    target = args.budget or max(1, int(round(len(candidates) * args.ratio)))
    selected_by_key: dict[str, dict[str, Any]] = {}
    strata = sorted(by_scene_task.items(), key=lambda item: (item[0][0], item[0][1]))
    base_quota = max(1, target // max(len(strata), 1))
    leftovers: list[dict[str, Any]] = []

    for (scene, task), group in strata:
        shuffled = list(group)
        rng.shuffle(shuffled)
        quota = min(len(shuffled), base_quota)
        for record in shuffled[:quota]:
            selected_by_key.setdefault(str(record["image_key"]), record)
        leftovers.extend(shuffled[quota:])

    rng.shuffle(leftovers)
    for record in leftovers:
        if len(selected_by_key) >= target:
            break
        selected_by_key.setdefault(str(record["image_key"]), record)

    selected = list(selected_by_key.values())[:target]
    write_jsonl(selected, args.output)
    summary = summarize_reference(selected, candidates, args)
    write_json(summary, args.summary_json)
    write_reference_summary_md(summary, args.summary_md)
    return summary


def summarize_reference(selected: Sequence[Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    task_counter: Counter[str] = Counter()
    scene_counter: Counter[str] = Counter()
    for record in selected:
        scene_counter[str(record.get("scene") or "unknown")] += 1
        for task, count in (record.get("task_counts") or {}).items():
            task_counter[str(task)] += int(count)
    return {
        "candidate_input": args.candidate_input,
        "output": args.output,
        "candidate_images": len(candidates),
        "selected_images": len(selected),
        "ratio": args.ratio,
        "seed": args.seed,
        "task_counts": dict(sorted(task_counter.items())),
        "scene_counts": dict(sorted(scene_counter.items())),
    }


def write_reference_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# PreSel-Traffic Reference Set Summary",
        "",
        f"- Candidate images: {summary['candidate_images']}",
        f"- Selected images: {summary['selected_images']}",
        f"- Ratio: {summary['ratio']}",
        f"- Seed: {summary['seed']}",
        "",
        "## Task Counts",
        "",
        "| Task | Count |",
        "|---|---:|",
    ]
    for task, count in summary.get("task_counts", {}).items():
        lines.append(f"| {task} | {count} |")
    write_text(lines, path)


def load_task_weights(path: str | None) -> dict[str, float]:
    if not path or not os.path.exists(path):
        return dict(DEFAULT_TASK_WEIGHTS)
    with open(path, "r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    raw = data.get("task_weights") if isinstance(data, dict) else None
    if not isinstance(raw, Mapping):
        raw = data
    weights = {task: safe_float(raw.get(task), 0.0) for task in TASKS}
    total = sum(weights.values())
    if total <= 0:
        return dict(DEFAULT_TASK_WEIGHTS)
    return {task: weights[task] / total for task in TASKS}


def load_features(path: str) -> dict[str, list[float]]:
    features: dict[str, list[float]] = {}
    if os.path.isdir(path):
        try:
            import numpy as np
        except ImportError as exc:
            raise SystemExit("Missing dependency: numpy is required to load feature npz files.") from exc
        for name in sorted(os.listdir(path)):
            if not name.startswith("features_") or not name.endswith(".npz"):
                continue
            data = np.load(os.path.join(path, name), allow_pickle=True)
            matrix = data["features"]
            keys = [str(item) for item in data["keys"].tolist()]
            for index, key in enumerate(keys):
                features[key] = [float(value) for value in matrix[index].tolist()]
        return features
    for record in read_jsonl(path):
        key = image_key(record)
        vector = record.get("feature") or record.get("embedding") or record.get("dinov2_feature")
        if key and isinstance(vector, list) and vector:
            features[key] = [float(value) for value in vector]
    return features


def load_cluster_centers(path: str | None) -> dict[int, list[float]]:
    if not path or not os.path.isdir(path):
        return {}
    npz_path = os.path.join(path, "visual_clusters.npz")
    if not os.path.exists(npz_path):
        return {}
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Missing dependency: numpy is required to load cluster centers.") from exc
    data = np.load(npz_path, allow_pickle=True)
    if "centers" not in data.files:
        return {}
    centers = data["centers"]
    return {index: [float(value) for value in centers[index].tolist()] for index in range(centers.shape[0])}


def load_clusters(path: str | None) -> dict[str, int]:
    if not path or not os.path.exists(path):
        return {}
    if os.path.isdir(path):
        npz_path = os.path.join(path, "visual_clusters.npz")
        if not os.path.exists(npz_path):
            return {}
        try:
            import numpy as np
        except ImportError as exc:
            raise SystemExit("Missing dependency: numpy is required to load cluster npz files.") from exc
        data = np.load(npz_path, allow_pickle=True)
        labels = data["labels"].tolist()
        keys = [str(item) for item in data["keys"].tolist()]
        return {key: int(labels[index]) for index, key in enumerate(keys)}
    clusters: dict[str, int] = {}
    for record in read_jsonl(path):
        key = image_key(record)
        cluster = record.get("visual_cluster") or record.get("cluster") or record.get("cluster_id")
        if key and cluster is not None:
            clusters[key] = safe_int(cluster)
    return clusters


def fallback_cluster(record: Mapping[str, Any], per_task_index: int, task_size: int) -> int:
    clusters = max(1, int(math.floor(0.01 * max(task_size, 1))))
    return per_task_index % clusters


def neighbor_centrality(
    key: str,
    keys: Sequence[str],
    features: Mapping[str, Sequence[float]],
    k: int,
    center: Sequence[float] | None = None,
) -> float:
    if key not in features:
        return 0.0
    if center is not None:
        return cosine_similarity(features[key], center)
    sims = []
    vector = features[key]
    for other in keys:
        if other == key or other not in features:
            continue
        sims.append(cosine_similarity(vector, features[other]))
    if not sims:
        return 0.0
    sims.sort(reverse=True)
    return float(mean(sims[:k]))


def select_core_images(args: argparse.Namespace) -> dict[str, Any]:
    candidates = [dict(record) for record in read_jsonl(args.candidate_input)]
    features = load_features(args.feature_input) if args.feature_input else {}
    clusters = load_clusters(args.cluster_input)
    centers = load_cluster_centers(args.cluster_input)
    weights = load_task_weights(args.task_importance)
    budget = args.budget or int(round(len(candidates) * args.ratio))
    selected_by_key: dict[str, dict[str, Any]] = {}
    all_ranked: list[dict[str, Any]] = []
    task_cluster_summary: dict[str, dict[str, int]] = {}

    for task in TASKS:
        task_records = [record for record in candidates if task in set(record.get("task_tags") or [])]
        if not task_records:
            continue
        groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for index, record in enumerate(task_records):
            key = str(record.get("image_key") or "")
            cluster = clusters.get(key, fallback_cluster(record, index, len(task_records)))
            groups[cluster].append(record)

        task_budget = int(round(weights.get(task, 0.0) * budget))
        assigned = 0
        for cluster, group in sorted(groups.items()):
            quota = int(math.floor(weights.get(task, 0.0) * len(group) / max(len(task_records), 1) * budget))
            if quota == 0 and args.min_per_cluster and assigned < task_budget:
                quota = 1
            quota = min(quota, len(group), max(task_budget - assigned, 0))
            keys = [str(item.get("image_key") or "") for item in group]
            ranked = []
            for item in group:
                item = dict(item)
                center = centers.get(cluster)
                nc = neighbor_centrality(str(item.get("image_key") or ""), keys, features, args.knn, center=center)
                item[f"nc_{task}"] = round(nc, 6)
                item["presel_task"] = task
                item["presel_cluster"] = cluster
                ranked.append(item)
            ranked.sort(key=lambda item: (safe_float(item.get(f"nc_{task}")), safe_int(item.get("qa_count"))), reverse=True)
            for item in ranked[:quota]:
                selected_by_key.setdefault(str(item["image_key"]), item)
            all_ranked.extend(ranked[quota:])
            assigned += quota
            task_cluster_summary[f"{task}|{cluster}"] = {"total": len(group), "quota": quota}

    if len(selected_by_key) < budget:
        all_ranked.sort(key=lambda item: (safe_float(item.get(f"nc_{item.get('presel_task')}")), safe_int(item.get("qa_count"))), reverse=True)
        for item in all_ranked:
            if len(selected_by_key) >= budget:
                break
            selected_by_key.setdefault(str(item["image_key"]), item)
    selected = list(selected_by_key.values())[:budget]
    for record in selected:
        record["selected_by"] = "presel-traffic-core"
        record["selection_ratio"] = args.ratio
        record["task_importance_weights"] = weights

    write_jsonl(selected, args.output)
    summary = summarize_core_selection(candidates, selected, args, weights, task_cluster_summary)
    write_json(summary, args.summary_json)
    write_core_summary_md(summary, args.summary_md)
    return summary


def summarize_core_selection(
    candidates: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    weights: Mapping[str, float],
    task_cluster_summary: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    task_counter: Counter[str] = Counter()
    scene_counter: Counter[str] = Counter()
    for record in selected:
        scene_counter[str(record.get("scene") or "unknown")] += 1
        for task, count in (record.get("task_counts") or {}).items():
            task_counter[str(task)] += int(count)
    return {
        "candidate_input": args.candidate_input,
        "feature_input": args.feature_input,
        "cluster_input": args.cluster_input,
        "task_importance": args.task_importance,
        "output": args.output,
        "candidate_images": len(candidates),
        "selected_images": len(selected),
        "ratio": args.ratio,
        "budget": args.budget,
        "task_weights": dict(weights),
        "task_counts": dict(sorted(task_counter.items())),
        "scene_counts": dict(sorted(scene_counter.items())),
        "task_cluster_summary_top50": dict(list(task_cluster_summary.items())[:50]),
    }


def write_core_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# PreSel-Traffic Core Selection Summary",
        "",
        f"- Candidate images: {summary['candidate_images']}",
        f"- Selected images: {summary['selected_images']}",
        f"- Ratio: {summary['ratio']}",
        "",
        "## Task Weights",
        "",
        "| Task | Weight |",
        "|---|---:|",
    ]
    for task, weight in summary.get("task_weights", {}).items():
        lines.append(f"| {task} | {float(weight):.6f} |")
    lines.extend(["", "## Selected QA Task Counts", "", "| Task | Count |", "|---|---:|"])
    for task, count in summary.get("task_counts", {}).items():
        lines.append(f"| {task} | {count} |")
    write_text(lines, path)


def make_mitsstyle_flat_and_sharegpt(args: argparse.Namespace) -> dict[str, Any]:
    selected = {str(record.get("image_key") or ""): dict(record) for record in read_jsonl(args.selected_images)}
    captions = load_caption_map(args.caption_input)
    size_map = load_image_sizes(args.image_size_input)
    qa_groups = group_qa_records_for_keys(read_jsonl(args.qa_input), set(selected))
    flat_records: list[dict[str, Any]] = []
    sharegpt_items: list[dict[str, Any]] = []
    missing_size = 0
    converted_bbox = 0

    for key, image_record_data in selected.items():
        qa_items = qa_groups.get(key, [])
        if not qa_items and not captions.get(key):
            continue
        first = qa_items[0] if qa_items else image_record_data
        image_rel = str(image_record_data.get("image_rel") or first.get("image_rel") or "")
        size = get_image_size(first, args.dataset_root, size_map)
        if size is None:
            missing_size += 1
            size = (args.default_image_width, args.default_image_height)
        width, height = size
        caption = str(image_record_data.get("optimized_caption") or captions.get(key) or "").strip()
        if not caption and args.backfill_captions_from_json:
            caption = caption_from_json_path(str(first.get("json_path") or image_record_data.get("json_path") or ""))
        sorted_qas = sorted(
            qa_items,
            key=lambda item: (TASK_ORDER.get(str(item.get("task") or ""), 99), str(item.get("id") or "")),
        )
        sample_qa_records: list[dict[str, Any]] = []
        for qa in sorted_qas[: args.max_qa_per_image]:
            record = dict(qa)
            record["selected_image_key"] = key
            record["selected_image_rel"] = image_rel
            record["selection_method"] = "presel-traffic-mitsstyle"
            if str(record.get("task") or "") == "localization":
                boxes = parse_bboxes(record.get("bboxes") or record.get("answer"))
                if boxes:
                    record["normalized_bboxes"] = boxes
                    record["answer_original"] = record.get("answer")
                    record["answer"] = format_absolute_bboxes(boxes, width=width, height=height)
                    record["bbox_coordinate_mode"] = "absolute_pixel_for_qwen"
                    record["image_width"] = width
                    record["image_height"] = height
                    converted_bbox += 1
            flat_records.append(record)
            sample_qa_records.append(record)
        chunk_size = max(1, int(args.max_qa_per_sharegpt_sample or args.max_qa_per_image))
        chunks = [sample_qa_records[index : index + chunk_size] for index in range(0, len(sample_qa_records), chunk_size)]
        if not chunks and caption:
            chunks = [[]]
        for chunk_index, qa_chunk in enumerate(chunks):
            conversations: list[dict[str, str]] = []
            if caption and (args.repeat_caption_per_chunk or chunk_index == 0):
                conversations.extend([
                    {"from": "human", "value": CAPTION_QUESTION},
                    {"from": "gpt", "value": caption},
                ])
            for record in qa_chunk:
                question = str(record.get("question") or "").strip()
                answer = str(record.get("answer") or "").strip()
                if question and answer:
                    conversations.extend([
                        {"from": "human", "value": question},
                        {"from": "gpt", "value": answer},
                    ])
            if not conversations:
                continue
            suffix = f"_part{chunk_index + 1:02d}" if len(chunks) > 1 else ""
            sharegpt_items.append({
                "id": f"{key.replace(':', '_').replace('/', '_')}{suffix}",
                "image": os.path.join(args.autodl_image_root, image_rel).replace("\\", "/"),
                "conversations": conversations,
                "meta": {
                    "image_key": key,
                    "original_id": image_record_data.get("original_id") or first.get("original_id"),
                    "image_rel": image_rel,
                    "scene": image_record_data.get("scene") or first.get("scene"),
                    "method": "presel-traffic-mitsstyle",
                    "caption_turn": bool(caption and (args.repeat_caption_per_chunk or chunk_index == 0)),
                    "qa_turns": len(qa_chunk),
                    "chunk_index": chunk_index,
                    "chunk_count": len(chunks),
                    "max_qa_per_sharegpt_sample": chunk_size,
                    "image_width": width,
                    "image_height": height,
                },
            })

    write_jsonl(flat_records, args.output)
    ensure_parent(args.sharegpt_output)
    with open(args.sharegpt_output, "w", encoding="utf-8") as handle:
        json.dump(sharegpt_items, handle, ensure_ascii=False, indent=2)
    summary = summarize_mitsstyle(flat_records, sharegpt_items, args, missing_size, converted_bbox)
    write_json(summary, args.summary_json)
    write_mitsstyle_summary_md(summary, args.summary_md)
    return summary


def summarize_mitsstyle(
    flat_records: Sequence[Mapping[str, Any]],
    sharegpt_items: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    missing_size: int,
    converted_bbox: int,
) -> dict[str, Any]:
    task_counts = Counter(str(record.get("task") or "unknown") for record in flat_records)
    scene_counts = Counter(str(item.get("meta", {}).get("scene") or "unknown") for item in sharegpt_items)
    caption_turns = sum(1 for item in sharegpt_items if item.get("meta", {}).get("caption_turn"))
    return {
        "selected_images": args.selected_images,
        "qa_input": args.qa_input,
        "caption_input": args.caption_input,
        "output": args.output,
        "sharegpt_output": args.sharegpt_output,
        "sharegpt_samples": len(sharegpt_items),
        "qa_turns": len(flat_records),
        "caption_turns": caption_turns,
        "missing_image_size_count": missing_size,
        "converted_localization_bbox_answers": converted_bbox,
        "max_qa_per_image": args.max_qa_per_image,
        "max_qa_per_sharegpt_sample": args.max_qa_per_sharegpt_sample,
        "task_counts": dict(sorted(task_counts.items())),
        "scene_counts": dict(sorted(scene_counts.items())),
    }


def write_mitsstyle_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# PreSel-Traffic MITS-Style Dataset Summary",
        "",
        f"- ShareGPT samples: {summary['sharegpt_samples']}",
        f"- QA turns: {summary['qa_turns']}",
        f"- Caption turns: {summary['caption_turns']}",
        f"- Converted localization bbox answers: {summary['converted_localization_bbox_answers']}",
        f"- Missing image size count: {summary['missing_image_size_count']}",
        "",
        "## Task Counts",
        "",
        "| Task | Count |",
        "|---|---:|",
    ]
    for task, count in summary.get("task_counts", {}).items():
        lines.append(f"| {task} | {count} |")
    write_text(lines, path)


def write_uniform_task_importance(args: argparse.Namespace) -> dict[str, Any]:
    weights = dict(DEFAULT_TASK_WEIGHTS)
    summary = {
        "method": "uniform_fallback",
        "note": "Use this only before real IRS loss is computed on AutoDL.",
        "task_weights": weights,
        "temperature": 1 / math.sqrt(len(TASKS)),
    }
    write_json(summary, args.output)
    lines = ["# Uniform Task Importance Fallback", "", "| Task | Weight |", "|---|---:|"]
    for task, weight in weights.items():
        lines.append(f"| {task} | {weight:.6f} |")
    write_text(lines, args.summary_md)
    return summary


def parser_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)


def parse_candidate_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build eval-clean PreSel-Traffic candidate pool.")
    parser.add_argument("--qa-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "evidence", "mits_evidence_qa.jsonl"))
    parser.add_argument("--caption-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "evidence", "mits_evidence_index.jsonl"))
    parser.add_argument("--output", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "presel_traffic", "traffic_candidate_pool.jsonl"))
    parser.add_argument("--summary-json", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "traffic_candidate_pool_summary.json"))
    parser.add_argument("--summary-md", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "traffic_candidate_pool_summary.md"))
    parser.add_argument("--exclude-jsonl", action="append", default=[])
    parser.add_argument("--require-images", action="store_true")
    parser.add_argument(
        "--backfill-captions-from-json",
        action="store_true",
        help="Slow full-scan option. Read original MITS JSON files to recover captions during candidate construction.",
    )
    parser_common_paths(parser)
    return parser.parse_args(argv)


def parse_reference_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build stratified PreSel-Traffic reference set.")
    parser.add_argument("--candidate-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "presel_traffic", "traffic_candidate_pool.jsonl"))
    parser.add_argument("--output", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "presel_traffic", "presel_traffic_reference_5pct.jsonl"))
    parser.add_argument("--summary-json", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "presel_traffic_reference_5pct_summary.json"))
    parser.add_argument("--summary-md", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "presel_traffic_reference_5pct_summary.md"))
    parser.add_argument("--ratio", type=float, default=0.05)
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260622)
    return parser.parse_args(argv)


def parse_core_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select PreSel-Traffic core images.")
    parser.add_argument("--candidate-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "presel_traffic", "traffic_candidate_pool.jsonl"))
    parser.add_argument("--feature-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "features", "dinov2_features.jsonl"))
    parser.add_argument("--cluster-input", default="")
    parser.add_argument("--task-importance", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "presel_traffic", "task_importance_traffic_presel_3b.json"))
    parser.add_argument("--output", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "selected_images_presel_traffic_core15.jsonl"))
    parser.add_argument("--summary-json", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "selected_images_presel_traffic_core15_summary.json"))
    parser.add_argument("--summary-md", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "selected_images_presel_traffic_core15_summary.md"))
    parser.add_argument("--ratio", type=float, default=0.15)
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--knn", type=int, default=5)
    parser.add_argument("--min-per-cluster", action="store_true")
    return parser.parse_args(argv)


def parse_mitsstyle_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MITS-style caption+QA ShareGPT data for selected images.")
    parser.add_argument("--selected-images", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "selected_images_presel_traffic_core15.jsonl"))
    parser.add_argument("--qa-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "evidence", "mits_evidence_qa.jsonl"))
    parser.add_argument("--caption-input", default=os.path.join(LOCAL_OUTPUTS_ROOT, "evidence", "mits_evidence_index.jsonl"))
    parser.add_argument("--image-size-input", default="")
    parser.add_argument("--output", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "zhdata-presel-traffic-core15-mitsstyle.jsonl"))
    parser.add_argument("--sharegpt-output", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "qa", "zhdata-presel-traffic-core15-mitsstyle_sharegpt_autodl.json"))
    parser.add_argument("--summary-json", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "zhdata-presel-traffic-core15-mitsstyle_summary.json"))
    parser.add_argument("--summary-md", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "zhdata-presel-traffic-core15-mitsstyle_summary.md"))
    parser.add_argument("--autodl-image-root", default="/root/autodl-tmp/data/dataset/images")
    parser.add_argument("--max-qa-per-image", type=int, default=64)
    parser.add_argument(
        "--max-qa-per-sharegpt-sample",
        type=int,
        default=0,
        help="Split one image into multiple ShareGPT samples after this many QA turns. 0 means no split.",
    )
    parser.add_argument(
        "--repeat-caption-per-chunk",
        action="store_true",
        help="Repeat the caption turn in every chunk when --max-qa-per-sharegpt-sample splits an image.",
    )
    parser.add_argument("--default-image-width", type=int, default=1920)
    parser.add_argument("--default-image-height", type=int, default=1080)
    parser.add_argument("--backfill-captions-from-json", action="store_true")
    parser_common_paths(parser)
    return parser.parse_args(argv)


def parse_uniform_importance_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write uniform task-importance fallback JSON.")
    parser.add_argument("--output", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "presel_traffic", "task_importance_traffic_presel_3b.json"))
    parser.add_argument("--summary-md", default=os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "task_importance_traffic_presel_3b_summary.md"))
    return parser.parse_args(argv)
