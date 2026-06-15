"""Build paper-style evidence indexes for the MITS dataset in zhData.

This script is the first step of the zhData pipeline. It streams original MITS
JSON files, extracts QA-level task/object/count/bbox metadata, and writes both
image-level and QA-level JSONL indexes for later subset construction.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple


DEFAULT_DATASET_ROOT = os.environ.get("DATASET_ROOT", r"D:\Code\PyCode\multi_traffic\src\data\archives\dataset")
DEFAULT_OUTPUT_DIR = os.environ.get("ZHDATA_EVIDENCE_OUTPUT_DIR", r"D:\Desktop\Daily\Master\MITSv2\zhData_outputs\evidence")
DEFAULT_INDEX_OUTPUT = os.path.join(DEFAULT_OUTPUT_DIR, "mits_evidence_index.jsonl")
DEFAULT_QA_OUTPUT = os.path.join(DEFAULT_OUTPUT_DIR, "mits_evidence_qa.jsonl")
DEFAULT_STATS_OUTPUT = os.path.join(DEFAULT_OUTPUT_DIR, "mits_evidence_stats.json")
DEFAULT_STATS_MD_OUTPUT = os.path.join(DEFAULT_OUTPUT_DIR, "mits_evidence_stats.md")
DEFAULT_ERRORS_OUTPUT = os.path.join(DEFAULT_OUTPUT_DIR, "mits_evidence_errors.jsonl")

QA_FIELD_ORDER = [
    "basecaption",
    "optimizedcaption",
    "foregroundqa",
    "backgroundqa",
    "reasoningqa",
    "eventreasoningqa",
    "llmqa",
]
PAPER_QA_FIELDS = ["foregroundqa", "backgroundqa"]

TASK_ORDER = ["background", "recognition", "counting", "localization", "reasoning"]

OBJECT_ALIASES = {
    "pedestrian": "person",
    "pedestrians": "person",
    "people": "person",
    "person": "person",
    "persons": "person",
    "vehicle": "vehicle",
    "vehicles": "vehicle",
    "car": "car",
    "cars": "car",
    "bus": "bus",
    "buses": "bus",
    "truck": "truck",
    "trucks": "truck",
    "bike": "bike",
    "bikes": "bike",
    "motorcycle": "motorcycle",
    "motorcycles": "motorcycle",
    "traffic cone": "traffic_cone",
    "traffic cones": "traffic_cone",
    "cone": "traffic_cone",
    "cones": "traffic_cone",
    "diversion sign": "diversion_sign",
    "diversion signs": "diversion_sign",
    "spill": "spill",
    "spills": "spill",
    "accident": "accident",
    "fire": "fire",
    "smoke": "smoke",
    "fire or smoke": "firesmoke",
    "firesmoke": "firesmoke",
    "construction": "construction",
    "traffic construction": "construction",
    "jam": "jam",
    "weather": "weather",
}

NUMBER_WORDS = {
    "zero": 0,
    "none": 0,
    "no": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

NO_OBJECT_PATTERNS = [
    r"\bthere (?:is|are) no\b",
    r"\bthere (?:is|are) zero\b",
    r"\bno [a-z0-9_\- ]+ (?:in|on|visible|present)\b",
    r"\bnot visible\b",
    r"\bnone (?:visible|present)\b",
    r"\bnot present\b",
    r"\bno object\b",
    r"\bno target\b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build zhData evidence indexes from original MITS JSON files.")
    parser.add_argument(
        "--dataset-root",
        default=DEFAULT_DATASET_ROOT,
        help="MITS dataset root containing images/ and vqas/.",
    )
    parser.add_argument("--index-output", default=DEFAULT_INDEX_OUTPUT, help="Image-level evidence JSONL output.")
    parser.add_argument("--qa-output", default=DEFAULT_QA_OUTPUT, help="QA-level evidence JSONL output.")
    parser.add_argument("--stats-output", default=DEFAULT_STATS_OUTPUT, help="Summary stats JSON output.")
    parser.add_argument("--stats-md-output", default=DEFAULT_STATS_MD_OUTPUT, help="Summary stats Markdown output.")
    parser.add_argument("--errors-output", default=DEFAULT_ERRORS_OUTPUT, help="JSONL file for skipped unreadable JSON files.")
    parser.add_argument("--limit", type=int, default=100, help="Maximum JSON files to scan. Use 0 with --allow-full-scan for all.")
    parser.add_argument("--allow-full-scan", action="store_true", help="Allow intentional full streaming scan.")
    parser.add_argument("--shard", action="append", dest="shards", help="Optional shard filter, repeatable.")
    parser.add_argument("--scene", action="append", dest="scenes", help="Optional scene/category filter, repeatable.")
    parser.add_argument(
        "--field-mode",
        choices=["paper", "all"],
        default="paper",
        help=(
            "QA field selection. 'paper' uses foregroundqa/backgroundqa to match the MITS ~5M VQA count; "
            "'all' also includes captions and human_examples_* turn lists for analysis."
        ),
    )
    parser.add_argument(
        "--include-field",
        action="append",
        dest="include_fields",
        help="Explicit QA field to include, repeatable. Overrides --field-mode when set.",
    )
    parser.add_argument("--progress-every", type=int, default=5000, help="Print progress every N samples.")
    return parser.parse_args()


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    value = str(text).replace("<image>", " ")
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value


def normalize_key(value: Any) -> str:
    text = str(value or "").replace("\\", "/").strip()
    text = re.sub(r"/+", "/", text)
    return text.rstrip("/")


def path_parts(path: str) -> List[str]:
    return [part for part in str(path).replace("\\", "/").split("/") if part]


def join_path(*parts: str) -> str:
    return os.path.normpath(os.path.join(*parts))


def long_path(path: str) -> str:
    """Return a Windows long-path-safe version of an absolute local path."""
    if os.name != "nt":
        return path
    normalized = os.path.abspath(path)
    if normalized.startswith("\\\\?\\"):
        return normalized
    if normalized.startswith("\\\\"):
        return "\\\\?\\UNC\\" + normalized.lstrip("\\")
    return "\\\\?\\" + normalized


def dataset_subdirs(dataset_root: str) -> Tuple[str, str]:
    return join_path(dataset_root, "images"), join_path(dataset_root, "vqas")


def is_mits_input_dir(name: str) -> bool:
    lowered = str(name).lower()
    return lowered == "integratedinput" or lowered.startswith("integratedinput_")


def require_safe_scan(limit: Optional[int], allow_full_scan: bool) -> None:
    if limit is None and not allow_full_scan:
        raise ValueError("Refusing full scan. Pass --limit N or --limit 0 --allow-full-scan.")


def iter_mits_json_paths(
    vqa_root: str,
    limit: Optional[int],
    allow_full_scan: bool,
    shards: Optional[Sequence[str]] = None,
    scenes: Optional[Sequence[str]] = None,
) -> Iterator[str]:
    require_safe_scan(limit=limit, allow_full_scan=allow_full_scan)
    shard_filter = set(shards or [])
    scene_filter = set(scenes or [])
    emitted = 0

    for shard in sorted(os.listdir(long_path(vqa_root))):
        if shard_filter and shard not in shard_filter:
            continue
        shard_dir = join_path(vqa_root, shard)
        if not os.path.isdir(long_path(shard_dir)):
            continue
        for scene in sorted(os.listdir(long_path(shard_dir))):
            if scene_filter and scene not in scene_filter:
                continue
            scene_dir = join_path(shard_dir, scene)
            if not os.path.isdir(long_path(scene_dir)):
                continue
            for input_name in sorted(os.listdir(long_path(scene_dir))):
                if not is_mits_input_dir(input_name):
                    continue
                input_dir = join_path(scene_dir, input_name)
                if not os.path.isdir(long_path(input_dir)):
                    continue
                for filename in sorted(os.listdir(long_path(input_dir))):
                    if not filename.lower().endswith(".json"):
                        continue
                    yield join_path(input_dir, filename)
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        return


def load_json(path: str) -> Dict[str, Any]:
    with open(long_path(path), "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def scene_from_path(json_path: str, item: Mapping[str, Any]) -> str:
    parts = path_parts(json_path)
    if len(parts) >= 3 and is_mits_input_dir(parts[-2]):
        return parts[-3]
    image = str(item.get("image") or "")
    image_parts = path_parts(image)
    for idx, part in enumerate(image_parts):
        if "_train_" in part and idx + 1 < len(image_parts):
            return image_parts[idx + 1]
    original_id = str(item.get("id") or "")
    id_parts = path_parts(original_id)
    if len(id_parts) >= 2:
        return id_parts[1]
    return "unknown"


def shard_from_path(json_path: str, item: Mapping[str, Any]) -> str:
    parts = path_parts(json_path)
    if len(parts) >= 4 and is_mits_input_dir(parts[-2]):
        return parts[-4]
    image = str(item.get("image") or "")
    for part in path_parts(image):
        if "_train_" in part:
            return part
    original_id = str(item.get("id") or "")
    id_parts = path_parts(original_id)
    return id_parts[0] if id_parts else "unknown"


def flatten_label_values(value: Any) -> Iterator[Tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if isinstance(child, Mapping):
                yield from flatten_label_values(child)
            else:
                yield str(key), child
    elif isinstance(value, list):
        for child in value:
            yield from flatten_label_values(child)


def positive_label_keys(item: Mapping[str, Any]) -> List[str]:
    positives = set()
    for key, value in flatten_label_values(item.get("categorylabel", [])):
        if isinstance(value, (int, float)) and value > 0:
            positives.add(str(key))
    return sorted(positives)


def base_labels(item: Mapping[str, Any]) -> Dict[str, Any]:
    labels: Dict[str, Any] = {}
    raw = item.get("baselabel", [])
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, Mapping):
                labels.update(entry)
    elif isinstance(raw, Mapping):
        labels.update(raw)
    return labels


def is_turn_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, Mapping) for item in value)


def turn_value(turn: Mapping[str, Any], key: str = "value") -> str:
    value = turn.get(key, "")
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def role_from_turn(turn: Mapping[str, Any], fallback: str) -> str:
    source = str(turn.get("from", turn.get("role", ""))).lower()
    if "question" in source or source in {"human", "user"}:
        return "user"
    if "answer" in source or source in {"assistant", "gpt"}:
        return "assistant"
    if "qwen" in source or "deepseek" in source:
        return "assistant"
    return fallback


def ordered_qa_fields(item: Mapping[str, Any], field_mode: str = "paper", include_fields: Optional[Sequence[str]] = None) -> List[str]:
    if include_fields:
        return [field for field in include_fields if is_turn_list(item.get(field))]
    if field_mode == "paper":
        return [field for field in PAPER_QA_FIELDS if is_turn_list(item.get(field))]

    fields = [field for field in QA_FIELD_ORDER if is_turn_list(item.get(field))]
    known = set(fields)
    for field, value in item.items():
        if field in known or field in {"baselabel", "categorylabel"}:
            continue
        if str(field).lower().endswith("_task_type") or "tasktype" in str(field).lower():
            continue
        if is_turn_list(value):
            fields.append(field)
    return fields


def iter_message_pairs(
    item: Mapping[str, Any],
    field_mode: str = "paper",
    include_fields: Optional[Sequence[str]] = None,
) -> Iterator[Tuple[str, str, str]]:
    for field in ordered_qa_fields(item, field_mode=field_mode, include_fields=include_fields):
        turns = item.get(field, [])
        if not isinstance(turns, list):
            continue

        for turn in turns:
            if isinstance(turn, Mapping) and "Question" in turn and "Answer" in turn:
                yield field, turn_value(turn, "Question"), turn_value(turn, "Answer")

        idx = 0
        while idx + 1 < len(turns):
            first = turns[idx]
            second = turns[idx + 1]
            if not isinstance(first, Mapping) or not isinstance(second, Mapping):
                idx += 1
                continue
            first_role = role_from_turn(first, "user")
            second_role = role_from_turn(second, "assistant")
            question = turn_value(first).strip()
            answer = turn_value(second).strip()
            if first_role == "user" and second_role == "assistant" and question and answer:
                yield field, question, answer
                idx += 2
            else:
                idx += 1


def infer_task(field: str, question: str) -> str:
    text = f"{field} {question}".lower()
    if any(key in text for key in ["how many", "number of", "count", "quantity"]):
        return "counting"
    if any(key in text for key in ["where", "location", "locate", "position", "bounding box", "bbox"]):
        return "localization"
    if any(key in text for key in ["why", "reason", "infer", "likely", "because", "cause"]):
        return "reasoning"
    if any(key in text for key in ["background", "road type", "weather", "time type", "traffic flow", "lighting condition"]):
        return "background"
    if "caption" in text:
        return "background"
    return "recognition"


def is_no_object_answer(text: Any) -> bool:
    value = normalize_text(text)
    if not value:
        return False
    return any(re.search(pattern, value) for pattern in NO_OBJECT_PATTERNS)


def extract_count(text: Any) -> Optional[int]:
    value = normalize_text(text)
    if not value:
        return None
    if is_no_object_answer(value):
        return 0
    match = re.search(r"(?<![\w.])-?\d+(?:\.\d+)?", value)
    if match:
        return int(round(float(match.group(0))))
    for word, number in NUMBER_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", value):
            return number
    return None


def sanitize_box(box: Sequence[float]) -> List[float]:
    x1, y1, x2, y2 = [float(value) for value in box[:4]]
    left, right = sorted([x1, x2])
    top, bottom = sorted([y1, y2])
    return [left, top, right, bottom]


def parse_bboxes(text: Any) -> List[List[float]]:
    if text is None:
        return []
    value = str(text)
    boxes: List[List[float]] = []

    pair_pattern = re.compile(
        r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*,\s*"
        r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
    )
    for match in pair_pattern.finditer(value):
        boxes.append(sanitize_box([float(match.group(i)) for i in range(1, 5)]))

    bracket_pattern = re.compile(
        r"[\[\(]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
        r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\]\)]"
    )
    for match in bracket_pattern.finditer(value):
        box = sanitize_box([float(match.group(i)) for i in range(1, 5)])
        if box not in boxes:
            boxes.append(box)
    return boxes


def bbox_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = sanitize_box(box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_size_bin(boxes: Sequence[Sequence[float]]) -> Optional[str]:
    if not boxes:
        return None
    mean_area = sum(bbox_area(box) for box in boxes) / len(boxes)
    if mean_area < 0.0025:
        return "small"
    if mean_area < 0.02:
        return "medium"
    return "large"


def count_bin(count: Optional[int]) -> Optional[str]:
    if count is None:
        return None
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count <= 3:
        return "2-3"
    return "4+"


def normalize_object_name(name: str) -> str:
    key = normalize_text(name).replace("_", " ")
    return OBJECT_ALIASES.get(key, key.replace(" ", "_"))


def extract_objects_from_bbox_answer(answer: str) -> List[str]:
    objects: List[str] = []
    for match in re.finditer(r"'([^']+)'\s*:", answer):
        objects.append(normalize_object_name(match.group(1)))
    for match in re.finditer(r'"([^"]+)"\s*:', answer):
        objects.append(normalize_object_name(match.group(1)))
    return sorted(set(objects))


def infer_object_classes(question: str, answer: str, positive_labels: Sequence[str]) -> List[str]:
    text = normalize_text(f"{question} {answer}")
    found = set(extract_objects_from_bbox_answer(answer))
    for phrase, canonical in OBJECT_ALIASES.items():
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            found.add(canonical)
    for label in positive_labels:
        label_norm = normalize_object_name(label)
        if label_norm in text.replace(" ", "_") or label_norm.replace("_", " ") in text:
            found.add(label_norm)
    return sorted(found) or ["unknown"]


def qa_record(
    sample_numeric_id: int,
    pair_index: int,
    field: str,
    question: str,
    answer: str,
    scene: str,
    shard: str,
    original_id: str,
    image_rel: str,
    json_path: str,
    positive_labels: Sequence[str],
) -> Dict[str, Any]:
    task = infer_task(field, question)
    boxes = parse_bboxes(answer)
    if task == "localization":
        count = len(boxes) if boxes else (0 if is_no_object_answer(answer) else None)
    else:
        count = extract_count(answer) if task in {"counting", "recognition"} else None
    object_classes = infer_object_classes(question, answer, positive_labels)
    return {
        "id": f"{sample_numeric_id}:{pair_index}",
        "sample_id": sample_numeric_id,
        "original_id": original_id,
        "image_rel": image_rel,
        "json_path": json_path,
        "scene": scene,
        "shard": shard,
        "field": field,
        "task": task,
        "question": question,
        "answer": answer,
        "object_classes": object_classes,
        "gt_count": count,
        "count_bin": count_bin(count),
        "bbox_count": len(boxes),
        "bbox_size_bin": bbox_size_bin(boxes),
        "bboxes": boxes,
        "has_positive_label": bool(positive_labels),
        "positive_labels": list(positive_labels),
        "no_object_answer": is_no_object_answer(answer),
    }


def image_record(
    numeric_id: int,
    json_path: str,
    item: Mapping[str, Any],
    qa_items: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    labels = base_labels(item)
    positive_labels = positive_label_keys(item)
    task_tags = sorted({str(qa.get("task")) for qa in qa_items})
    object_classes = sorted({obj for qa in qa_items for obj in qa.get("object_classes", []) if obj != "unknown"})
    return {
        "id": numeric_id,
        "original_id": item.get("id"),
        "json_path": json_path,
        "image_rel": item.get("image"),
        "scene": scene_from_path(json_path, item),
        "shard": shard_from_path(json_path, item),
        "road_type": labels.get("Road Type"),
        "weather_type": labels.get("Weather Type"),
        "time_type": labels.get("Time Type"),
        "positive_labels": positive_labels,
        "task_tags": task_tags,
        "object_classes": object_classes,
        "qa_count": len(qa_items),
        "counting_positive_qa": sum(1 for qa in qa_items if qa.get("task") == "counting" and (qa.get("gt_count") or 0) > 0),
        "counting_zero_qa": sum(1 for qa in qa_items if qa.get("task") == "counting" and qa.get("gt_count") == 0),
        "localization_positive_qa": sum(1 for qa in qa_items if qa.get("task") == "localization" and (qa.get("bbox_count") or 0) > 0),
        "localization_zero_qa": sum(1 for qa in qa_items if qa.get("task") == "localization" and qa.get("no_object_answer")),
    }


def ensure_parent(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def write_jsonl(records: Iterable[Mapping[str, Any]], path: str) -> int:
    ensure_parent(path)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
            count += 1
    return count


def add_counter(counter: Counter, *values: Optional[str]) -> None:
    if all(value is not None and value != "" for value in values):
        counter["|".join(str(value) for value in values)] += 1


def update_stats(stats: Dict[str, Any], image: Mapping[str, Any], qa_items: Sequence[Mapping[str, Any]]) -> None:
    stats["images_total"] += 1
    stats["qa_total"] += len(qa_items)
    stats["by_scene"][image.get("scene", "unknown")] += 1
    stats["by_shard"][image.get("shard", "unknown")] += 1

    for qa in qa_items:
        task = qa.get("task", "unknown")
        scene = qa.get("scene", "unknown")
        field = qa.get("field", "unknown")
        stats["qa_by_field"][field] += 1
        stats["qa_by_field_task"][f"{field}|{task}"] += 1
        stats["qa_by_task"][task] += 1
        stats["qa_by_scene_task"][f"{scene}|{task}"] += 1
        if qa.get("count_bin") is not None:
            stats["qa_by_task_count_bin"][f"{task}|{qa.get('count_bin')}"] += 1
        if qa.get("bbox_size_bin") is not None:
            stats["qa_by_task_bbox_size"][f"{task}|{qa.get('bbox_size_bin')}"] += 1
        for obj in qa.get("object_classes", []):
            stats["qa_by_task_object"][f"{task}|{obj}"] += 1
            if qa.get("count_bin") is not None:
                stats["qa_by_task_object_count_bin"][f"{task}|{obj}|{qa.get('count_bin')}"] += 1
            if qa.get("bbox_size_bin") is not None:
                stats["qa_by_task_object_bbox_size"][f"{task}|{obj}|{qa.get('bbox_size_bin')}"] += 1


def serializable_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, Counter):
            result[key] = dict(sorted(value.items()))
        else:
            result[key] = value
    return result


def top_items(counter: Mapping[str, int], limit: int = 20) -> List[Tuple[str, int]]:
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]


def write_stats_md(stats: Mapping[str, Any], path: str) -> None:
    ensure_parent(path)
    lines: List[str] = []
    lines.append("# MITS Evidence Index Stats")
    lines.append("")
    lines.append(f"- Images: {stats.get('images_total', 0)}")
    lines.append(f"- QA pairs: {stats.get('qa_total', 0)}")
    if stats.get("field_mode"):
        lines.append(f"- Field mode: {stats.get('field_mode')}")
    if stats.get("included_fields"):
        lines.append(f"- Included fields: {', '.join(stats.get('included_fields', []))}")
    lines.append("")

    for title, key in [
        ("Images By Scene", "by_scene"),
        ("QA By Field", "qa_by_field"),
        ("QA By Field And Task", "qa_by_field_task"),
        ("QA By Task", "qa_by_task"),
        ("QA By Scene And Task", "qa_by_scene_task"),
        ("QA By Task And Count Bin", "qa_by_task_count_bin"),
        ("QA By Task And BBox Size", "qa_by_task_bbox_size"),
        ("QA By Task And Object", "qa_by_task_object"),
    ]:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Key | Count |")
        lines.append("|---|---:|")
        for name, count in top_items(stats.get(key, {}), limit=50):
            lines.append(f"| {name} | {count} |")
        lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def build_records(args: argparse.Namespace) -> Tuple[int, int, Dict[str, Any]]:
    _image_root, vqa_root = dataset_subdirs(args.dataset_root)
    limit = None if args.limit == 0 else args.limit
    stats: Dict[str, Any] = {
        "dataset_root": args.dataset_root,
        "field_mode": args.field_mode,
        "included_fields": list(args.include_fields or (PAPER_QA_FIELDS if args.field_mode == "paper" else ["all_turn_list_fields"])),
        "images_total": 0,
        "qa_total": 0,
        "by_scene": Counter(),
        "by_shard": Counter(),
        "qa_by_field": Counter(),
        "qa_by_field_task": Counter(),
        "qa_by_task": Counter(),
        "qa_by_scene_task": Counter(),
        "qa_by_task_count_bin": Counter(),
        "qa_by_task_bbox_size": Counter(),
        "qa_by_task_object": Counter(),
        "qa_by_task_object_count_bin": Counter(),
        "qa_by_task_object_bbox_size": Counter(),
        "errors_total": 0,
        "errors_by_type": Counter(),
    }

    ensure_parent(args.index_output)
    ensure_parent(args.qa_output)
    ensure_parent(args.errors_output)
    image_count = 0
    qa_count = 0

    with (
        open(args.index_output, "w", encoding="utf-8") as index_handle,
        open(args.qa_output, "w", encoding="utf-8") as qa_handle,
        open(args.errors_output, "w", encoding="utf-8") as errors_handle,
    ):
        for numeric_id, json_path in enumerate(
            iter_mits_json_paths(
                vqa_root=vqa_root,
                limit=limit,
                allow_full_scan=args.allow_full_scan,
                shards=args.shards,
                scenes=args.scenes,
            )
        ):
            try:
                item = load_json(json_path)
            except (FileNotFoundError, PermissionError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                stats["errors_total"] += 1
                stats["errors_by_type"][type(exc).__name__] += 1
                errors_handle.write(
                    json.dumps(
                        {
                            "json_path": json_path,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue
            scene = scene_from_path(json_path, item)
            shard = shard_from_path(json_path, item)
            positive_labels = positive_label_keys(item)
            qa_items = [
                qa_record(
                    sample_numeric_id=numeric_id,
                    pair_index=pair_index,
                    field=field,
                    question=question,
                    answer=answer,
                    scene=scene,
                    shard=shard,
                    original_id=str(item.get("id") or ""),
                    image_rel=str(item.get("image") or ""),
                    json_path=json_path,
                    positive_labels=positive_labels,
                )
                for pair_index, (field, question, answer) in enumerate(
                    iter_message_pairs(item, field_mode=args.field_mode, include_fields=args.include_fields)
                )
            ]
            image = image_record(numeric_id=numeric_id, json_path=json_path, item=item, qa_items=qa_items)
            index_handle.write(json.dumps(image, ensure_ascii=False) + "\n")
            image_count += 1

            for qa in qa_items:
                qa_handle.write(json.dumps(qa, ensure_ascii=False) + "\n")
                qa_count += 1

            update_stats(stats, image, qa_items)
            if args.progress_every > 0 and image_count % args.progress_every == 0:
                print(f"Processed {image_count} images, {qa_count} QA pairs...")

    return image_count, qa_count, serializable_stats(stats)


def main() -> None:
    args = parse_args()
    image_count, qa_count, stats = build_records(args)

    ensure_parent(args.stats_output)
    with open(args.stats_output, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    write_stats_md(stats, args.stats_md_output)

    print(f"Wrote {image_count} image records to {args.index_output}")
    print(f"Wrote {qa_count} QA records to {args.qa_output}")
    print(f"Wrote stats to {args.stats_output}")
    print(f"Wrote stats markdown to {args.stats_md_output}")
    if stats.get("errors_total"):
        print(f"Skipped {stats['errors_total']} unreadable JSON files; see {args.errors_output}")


if __name__ == "__main__":
    main()
