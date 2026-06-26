"""Scoring utilities for zhData MITS evaluation predictions."""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from zhdata.utils.io import ensure_parent, read_json_or_jsonl, write_json, write_jsonl

TASK_ORDER = ["background", "recognition", "counting", "localization", "reasoning"]
AUTO_SCORE_TASKS = {"recognition", "counting", "localization"}
JUDGE_TASKS = {"background", "reasoning"}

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
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "there",
    "these",
    "this",
    "to",
    "with",
}

NO_OBJECT_PATTERNS = [
    r"\bthere (?:is|are) no\b",
    r"\bno [a-z0-9_\- ]+ (?:in|on|visible|present)\b",
    r"\bnot visible\b",
    r"\bnone (?:visible|present)\b",
    r"\bnot present\b",
    r"\bno object\b",
    r"\bno target\b",
    r"\b(?:does|do|did) not contain\b",
    r"\bdoesn't contain\b",
]


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    value = str(text).replace("<image>", " ")
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value


def normalize_answer_text(text: Any) -> str:
    value = normalize_text(text)
    value = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", value)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def extract_yes_no(text: Any) -> str | None:
    value = normalize_text(text)
    if not value:
        return None
    if re.match(r"^(yes|yeah|yep|true)\b", value):
        return "yes"
    if re.match(r"^(no|nope|false)\b", value):
        return "no"
    if any(re.search(pattern, value) for pattern in NO_OBJECT_PATTERNS):
        return "no"
    if re.search(r"\bthere (?:is|are) (?:a|an|some|one|two|three|four|five|\d+)\b", value):
        return "yes"
    return None


def is_no_object_answer(text: Any) -> bool:
    value = normalize_text(text)
    if not value:
        return False
    return extract_yes_no(value) == "no" or any(re.search(pattern, value) for pattern in NO_OBJECT_PATTERNS)


def extract_count(text: Any) -> int | None:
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
    compound = re.search(
        r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[ -]"
        r"(one|two|three|four|five|six|seven|eight|nine)\b",
        value,
    )
    if compound:
        return NUMBER_WORDS[compound.group(1)] + NUMBER_WORDS[compound.group(2)]
    return None


def parse_bboxes(text: Any) -> list[list[float]]:
    if text is None:
        return []
    value = str(text)
    boxes: list[list[float]] = []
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


def sanitize_box(box: Sequence[float]) -> list[float]:
    x1, y1, x2, y2 = [float(value) for value in box[:4]]
    left, right = sorted([x1, x2])
    top, bottom = sorted([y1, y2])
    return [left, top, right, bottom]


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def is_absolute_bbox(box: Sequence[float]) -> bool:
    return max(abs(float(value)) for value in box[:4]) > 1.5


def normalize_bbox_if_absolute(box: Sequence[float], width: float, height: float) -> list[float]:
    sanitized = sanitize_box(box)
    if not is_absolute_bbox(sanitized):
        return sanitized
    if width <= 0 or height <= 0:
        return sanitized
    return [
        sanitized[0] / width,
        sanitized[1] / height,
        sanitized[2] / width,
        sanitized[3] / height,
    ]


def normalize_bboxes_for_iou(
    boxes: Sequence[Sequence[float]],
    width: float,
    height: float,
) -> tuple[list[list[float]], dict[str, Any]]:
    normalized: list[list[float]] = []
    absolute_count = 0
    for box in boxes:
        sanitized = sanitize_box(box)
        if is_absolute_bbox(sanitized):
            absolute_count += 1
        normalized.append(normalize_bbox_if_absolute(sanitized, width, height))
    return normalized, {
        "absolute_bbox_count": absolute_count,
        "normalized_bbox_count": max(0, len(boxes) - absolute_count),
        "image_width": width,
        "image_height": height,
    }


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = sanitize_box(box_a)
    bx1, by1, bx2, by2 = sanitize_box(box_b)
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def greedy_bbox_score(pred_boxes: Sequence[Sequence[float]], gt_boxes: Sequence[Sequence[float]]) -> tuple[float, dict[str, Any]]:
    if not gt_boxes:
        return (1.0 if not pred_boxes else 0.0), {
            "gt_boxes": 0,
            "pred_boxes": len(pred_boxes),
            "matched": 0,
            "ious": [],
            "iou50": 1.0 if not pred_boxes else 0.0,
        }
    candidates: list[tuple[float, int, int]] = []
    for pred_index, pred in enumerate(pred_boxes):
        for gt_index, gt in enumerate(gt_boxes):
            candidates.append((bbox_iou(pred, gt), pred_index, gt_index))
    candidates.sort(reverse=True, key=lambda item: item[0])
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    matched_ious: list[float] = []
    for iou, pred_index, gt_index in candidates:
        if pred_index in used_pred or gt_index in used_gt:
            continue
        used_pred.add(pred_index)
        used_gt.add(gt_index)
        matched_ious.append(iou)
        if len(used_gt) == len(gt_boxes):
            break
    score = sum(matched_ious) / max(1, len(gt_boxes))
    iou50 = sum(1 for iou in matched_ious if iou >= 0.5) / max(1, len(gt_boxes))
    return score, {
        "gt_boxes": len(gt_boxes),
        "pred_boxes": len(pred_boxes),
        "matched": len(matched_ious),
        "ious": matched_ious,
        "iou50": iou50,
    }


def box_center(box: Sequence[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = sanitize_box(box)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def box_diag(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = sanitize_box(box)
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return math.sqrt(width * width + height * height)


def center_proximity_score(pred_boxes: Sequence[Sequence[float]], gt_boxes: Sequence[Sequence[float]]) -> float:
    if not gt_boxes:
        return 1.0 if not pred_boxes else 0.0
    if not pred_boxes:
        return 0.0
    scores: list[float] = []
    for gt in gt_boxes:
        gx, gy = box_center(gt)
        scale = max(box_diag(gt), 0.03)
        best = 0.0
        for pred in pred_boxes:
            px, py = box_center(pred)
            dist = math.sqrt((px - gx) ** 2 + (py - gy) ** 2)
            best = max(best, max(0.0, 1.0 - dist / (3.0 * scale)))
        scores.append(best)
    return sum(scores) / len(scores)


def relaxed_bbox_score(pred_boxes: Sequence[Sequence[float]], gt_boxes: Sequence[Sequence[float]]) -> tuple[float, dict[str, Any]]:
    strict_score, detail = greedy_bbox_score(pred_boxes, gt_boxes)
    ious = [float(value) for value in detail.get("ious", [])]
    gt_count = max(1, int(detail.get("gt_boxes") or len(gt_boxes) or 1))
    iou30 = sum(1 for value in ious if value >= 0.3) / gt_count
    iou50 = sum(1 for value in ious if value >= 0.5) / gt_count
    center_score = center_proximity_score(pred_boxes, gt_boxes)
    relaxed = max(strict_score, 0.65 * strict_score + 0.20 * iou30 + 0.15 * center_score)
    relaxed_detail = dict(detail)
    relaxed_detail.update(
        {
            "strict_iou_score": strict_score,
            "iou30": iou30,
            "iou50": iou50,
            "center_proximity": center_score,
        }
    )
    return clamp_score(relaxed) or 0.0, relaxed_detail


def content_tokens(text: Any) -> list[str]:
    value = normalize_answer_text(text)
    return [token for token in value.split() if token and token not in STOPWORDS]


def token_f1(reference: Any, prediction: Any) -> float:
    ref_tokens = content_tokens(reference)
    pred_tokens = content_tokens(prediction)
    if not ref_tokens or not pred_tokens:
        return 0.0
    ref_counts = Counter(ref_tokens)
    pred_counts = Counter(pred_tokens)
    overlap = sum(min(ref_counts[token], pred_counts[token]) for token in ref_counts)
    if overlap <= 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def relaxed_text_score(reference: Any, prediction: Any) -> tuple[float, dict[str, Any]]:
    ref_text = normalize_answer_text(reference)
    pred_text = normalize_answer_text(prediction)
    exact = 1.0 if pred_text == ref_text and ref_text else 0.0
    f1 = token_f1(reference, prediction)
    containment = 0.0
    if ref_text and pred_text and (ref_text in pred_text or pred_text in ref_text):
        containment = min(1.0, len(pred_text.split()) / max(1, len(ref_text.split())))
    score = max(exact, f1, containment)
    return score, {"gt_text": ref_text, "pred_text": pred_text, "token_f1": f1, "containment": containment}


def infer_answer_type(task: str, question: str, answer: str) -> str:
    if task == "counting":
        return "count"
    if task == "localization":
        return "bbox"
    if extract_yes_no(answer) is not None:
        return "yesno"
    if parse_bboxes(answer):
        return "bbox"
    return "text"


def clamp_score(value: Any) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(score):
        return None
    return max(0.0, min(1.0, score))


def load_judge_scores(path: str | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    scores: dict[str, dict[str, Any]] = {}
    for item in read_json_or_jsonl(path):
        sample_id = item.get("id", item.get("sample_id"))
        if sample_id is None:
            continue
        scores[str(sample_id)] = {
            "id": item.get("id", sample_id),
            "score": item.get("score", item.get("judge_score")),
            "source": item.get("source", item.get("judge_source", "judge")),
            "raw": dict(item),
        }
    return scores


def score_prediction(
    record: Mapping[str, Any],
    judge_score: Mapping[str, Any] | None = None,
    scoring_profile: str = "strict",
) -> dict[str, Any]:
    task = str(record.get("task") or "").lower()
    answer = str(record.get("answer") or "")
    prediction = str(record.get("prediction") or "")
    answer_type = str(record.get("answer_type") or infer_answer_type(task, str(record.get("question") or ""), answer))
    result: dict[str, Any] = {
        "score": None,
        "score_source": "none",
        "needs_judge": False,
        "score_detail": {},
    }
    if scoring_profile not in {"strict", "relaxed"}:
        raise ValueError(f"Unsupported scoring profile: {scoring_profile}")
    if scoring_profile == "relaxed":
        strict_result = score_prediction(record, judge_score=judge_score, scoring_profile="strict")
    else:
        strict_result = None

    if judge_score is not None:
        result["score"] = clamp_score(judge_score.get("score"))
        result["score_source"] = judge_score.get("source", "judge")
        result["score_detail"] = {key: value for key, value in judge_score.items() if key not in {"id", "score"}}
        return result
    if task in JUDGE_TASKS:
        result["needs_judge"] = True
        return result
    if task == "counting" or answer_type == "count":
        gt_count = extract_count(answer)
        pred_count = extract_count(prediction)
        result["score_detail"] = {"gt_count": gt_count, "pred_count": pred_count}
        if gt_count is None or pred_count is None:
            return result
        result["score"] = max(0.0, 1.0 - abs(pred_count - gt_count) / max(gt_count, 1))
        result["score_source"] = "auto_count"
        return result
    if task == "localization" or answer_type == "bbox":
        gt_boxes = parse_bboxes(answer)
        pred_boxes = parse_bboxes(prediction)
        image_width = safe_float(record.get("image_width") or record.get("width"))
        image_height = safe_float(record.get("image_height") or record.get("height"))
        gt_boxes, gt_coord_detail = normalize_bboxes_for_iou(gt_boxes, image_width, image_height)
        pred_boxes, pred_coord_detail = normalize_bboxes_for_iou(pred_boxes, image_width, image_height)
        if not gt_boxes and is_no_object_answer(answer):
            result["score"] = 1.0 if not pred_boxes and is_no_object_answer(prediction) else 0.0
            result["score_source"] = "auto_no_object_localization"
            result["score_detail"] = {
                "gt_boxes": 0,
                "pred_boxes": len(pred_boxes),
                "gt_no_object": True,
                "pred_no_object": is_no_object_answer(prediction),
                "bbox_coordinate_normalization": {
                    "gt": gt_coord_detail,
                    "prediction": pred_coord_detail,
                },
            }
            return result
        if not gt_boxes:
            result["score_detail"] = {
                "error": "no_ground_truth_bbox",
                "bbox_coordinate_normalization": {
                    "gt": gt_coord_detail,
                    "prediction": pred_coord_detail,
                },
            }
            return result
        if scoring_profile == "relaxed":
            score, detail = relaxed_bbox_score(pred_boxes, gt_boxes)
            result["score_source"] = "relaxed_bbox_iou_center"
        else:
            score, detail = greedy_bbox_score(pred_boxes, gt_boxes)
            result["score_source"] = "auto_bbox_iou"
        detail["bbox_coordinate_normalization"] = {
            "gt": gt_coord_detail,
            "prediction": pred_coord_detail,
        }
        result["score"] = score
        result["score_detail"] = detail
        if strict_result is not None:
            attach_strict_score(result, strict_result)
        return result
    gt_yes_no = extract_yes_no(answer)
    pred_yes_no = extract_yes_no(prediction)
    if gt_yes_no is not None:
        result["score"] = 1.0 if pred_yes_no == gt_yes_no else 0.0
        result["score_source"] = "auto_yesno"
        result["score_detail"] = {"gt_yes_no": gt_yes_no, "pred_yes_no": pred_yes_no}
        return result
    gt_text = normalize_answer_text(answer)
    pred_text = normalize_answer_text(prediction)
    if scoring_profile == "relaxed":
        result["score"], result["score_detail"] = relaxed_text_score(answer, prediction)
        result["score_source"] = "relaxed_text_f1"
        if strict_result is not None:
            attach_strict_score(result, strict_result)
    else:
        result["score"] = 1.0 if pred_text == gt_text and gt_text else 0.0
        result["score_source"] = "auto_exact_match"
        result["score_detail"] = {"gt_text": gt_text, "pred_text": pred_text}
    return result


def attach_strict_score(result: dict[str, Any], strict_result: Mapping[str, Any]) -> None:
    result["strict_score"] = strict_result.get("score")
    result["strict_score_source"] = strict_result.get("score_source")
    result["score_detail"] = {
        **dict(result.get("score_detail") or {}),
        "strict_score_detail": strict_result.get("score_detail", {}),
    }


def summarize_scores(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_scene: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[str(record.get("task") or "unknown").lower()].append(record)
        by_scene[str(record.get("scene") or "unknown")].append(record)

    task_summary: dict[str, dict[str, Any]] = {}
    for task in TASK_ORDER:
        task_records = by_task.get(task, [])
        scored = [float(record["score"]) for record in task_records if record.get("score") is not None]
        task_summary[task] = {
            "n": len(task_records),
            "scored_n": len(scored),
            "score": sum(scored) / len(scored) if scored else None,
            "complete": len(task_records) > 0 and len(scored) == len(task_records),
        }

    scene_summary: dict[str, dict[str, Any]] = {}
    for scene, scene_records in sorted(by_scene.items()):
        scored = [float(record["score"]) for record in scene_records if record.get("score") is not None]
        scene_summary[scene] = {
            "n": len(scene_records),
            "scored_n": len(scored),
            "score": sum(scored) / len(scored) if scored else None,
        }

    auto_tasks = [task for task in ("recognition", "counting", "localization") if task_summary[task]["scored_n"] > 0]
    automated_avg = sum(float(task_summary[task]["score"]) for task in auto_tasks) / len(auto_tasks) if auto_tasks else None
    all_scored = [float(record["score"]) for record in records if record.get("score") is not None]
    full_avg = None
    if all(task_summary[task]["score"] is not None for task in TASK_ORDER):
        full_avg = sum(float(task_summary[task]["score"]) for task in TASK_ORDER) / len(TASK_ORDER)

    return {
        "total": len(records),
        "scored_total": len(all_scored),
        "needs_judge_total": sum(1 for record in records if record.get("needs_judge")),
        "automated_avg": automated_avg,
        "full_avg": full_avg,
        "full_avg_complete": full_avg is not None,
        "tasks": task_summary,
        "scenes": scene_summary,
        "score_sources": dict(Counter(str(record.get("score_source") or "none") for record in records)),
    }


def judge_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": record.get("id"),
        "task": record.get("task"),
        "field": record.get("field"),
        "scene": record.get("scene"),
        "image": record.get("image"),
        "question": record.get("question"),
        "reference_answer": record.get("answer"),
        "prediction": record.get("prediction"),
        "score": None,
        "judge_instruction": "Score the prediction against the reference answer from 0 to 1.",
    }


def write_summary_csv(summary: Mapping[str, Any], path: str) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task", "n", "scored_n", "score", "complete"])
        writer.writeheader()
        for task in TASK_ORDER:
            row = dict(summary.get("tasks", {}).get(task, {}))
            row["task"] = task
            writer.writerow(row)


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# zhData Eval Score Summary",
        "",
        f"- Predictions: {summary.get('predictions')}",
        f"- Model label: {summary.get('model_label')}",
        f"- Scoring profile: {summary.get('scoring_profile', 'strict')}",
        f"- Total: {summary.get('total')}",
        f"- Scored total: {summary.get('scored_total')}",
        f"- Needs judge total: {summary.get('needs_judge_total')}",
        f"- Automated avg: {format_score(summary.get('automated_avg'))}",
        f"- Full avg: {format_score(summary.get('full_avg'))}",
        "",
        "## Task Scores",
        "",
        "| Task | N | Scored | Score | Complete |",
        "|---|---:|---:|---:|---|",
    ]
    for task in TASK_ORDER:
        item = summary.get("tasks", {}).get(task, {})
        lines.append(
            f"| {task} | {item.get('n', 0)} | {item.get('scored_n', 0)} | "
            f"{format_score(item.get('score'))} | {item.get('complete', False)} |"
        )
    lines.extend(["", "## Scene Scores", "", "| Scene | N | Scored | Score |", "|---|---:|---:|---:|"])
    for scene, item in summary.get("scenes", {}).items():
        lines.append(f"| {scene} | {item.get('n', 0)} | {item.get('scored_n', 0)} | {format_score(item.get('score'))} |")
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def format_score(value: Any) -> str:
    if value is None:
        return "incomplete"
    return f"{float(value) * 100:.2f}"


def score_predictions(
    predictions_path: str,
    output_dir: str,
    judge_scores_path: str | None = None,
    scoring_profile: str = "strict",
) -> dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    judge_scores = load_judge_scores(judge_scores_path)
    scored_records: list[dict[str, Any]] = []
    judge_needed: list[dict[str, Any]] = []
    for record in read_json_or_jsonl(predictions_path):
        item = dict(record)
        score_info = score_prediction(
            item,
            judge_score=judge_scores.get(str(item.get("id"))),
            scoring_profile=scoring_profile,
        )
        item.update(score_info)
        scored_records.append(item)
        if item.get("needs_judge"):
            judge_needed.append(judge_record(item))

    summary = summarize_scores(scored_records)
    summary.update(
        {
            "predictions": predictions_path,
            "model_label": scored_records[0].get("model_label") if scored_records else None,
            "model_path": scored_records[0].get("model_path") if scored_records else None,
            "adapter_path": scored_records[0].get("adapter_path") if scored_records else None,
            "judge_scores": judge_scores_path,
            "scoring_profile": scoring_profile,
            "outputs": {
                "summary_json": os.path.join(output_dir, "summary.json"),
                "summary_csv": os.path.join(output_dir, "summary.csv"),
                "summary_md": os.path.join(output_dir, "summary.md"),
                "per_sample_scores": os.path.join(output_dir, "per_sample_scores.jsonl"),
                "judge_background_reasoning": os.path.join(output_dir, "judge_background_reasoning.jsonl"),
            },
        }
    )
    write_jsonl(scored_records, summary["outputs"]["per_sample_scores"])
    write_jsonl(judge_needed, summary["outputs"]["judge_background_reasoning"])
    write_json(summary, summary["outputs"]["summary_json"])
    write_summary_csv(summary, summary["outputs"]["summary_csv"])
    write_summary_md(summary, summary["outputs"]["summary_md"])
    return summary
