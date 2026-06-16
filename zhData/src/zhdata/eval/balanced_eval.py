"""Build a small scene-task balanced held-out MITS eval set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from zhdata.data.identity import collect_identity_keys
from zhdata.utils.io import ensure_dir, long_path, read_jsonl, write_json, write_jsonl, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT, eval_dir, image_root as dataset_image_root

TASKS = ["background", "recognition", "counting", "localization", "reasoning"]
SCENES = ["accident", "construction", "firesmoke", "jam", "person_vehicle", "spill", "weather"]
PAPER_FIELDS = {"foregroundqa", "backgroundqa"}
DIFFICULTY_MODES = {"hard", "easy"}


def stable_unit(value: str, seed: int) -> float:
    digest = hashlib.blake2b(f"{seed}:{value}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(2**64 - 1)


def stable_key(record: Mapping[str, Any]) -> str:
    return str(record.get("id") or f"{record.get('image_rel')}::{record.get('question')}::{record.get('answer')}")


def answer_type(record: Mapping[str, Any]) -> str:
    task = str(record.get("task") or "")
    if task == "counting":
        return "count"
    if task == "localization":
        return "bbox"
    answer = str(record.get("answer") or "").strip().lower()
    if answer.startswith(("yes", "no")):
        return "yesno"
    return "text"


def eval_difficulty_score(record: Mapping[str, Any], seed: int) -> float:
    task = str(record.get("task") or "")
    score = stable_unit(stable_key(record), seed) * 0.01
    if task == "counting":
        score += {"0": 0.1, "1": 0.4, "2-3": 0.7, "4+": 1.0}.get(str(record.get("count_bin") or ""), 0.0)
    elif task == "localization":
        score += 1.0 if int(record.get("bbox_count") or 0) > 0 else 0.25
        score += {"small": 0.6, "medium": 0.35, "large": 0.15}.get(str(record.get("bbox_size_bin") or ""), 0.0)
    elif task == "reasoning":
        score += 0.5
    elif task == "recognition":
        score += 0.35 if not record.get("no_object_answer") else 0.1
    return score


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def text_length_bucket(record: Mapping[str, Any]) -> float:
    text = f"{record.get('question') or ''} {record.get('answer') or ''}"
    length = len(text)
    if length <= 80:
        return 0.0
    if length <= 160:
        return 0.1
    if length <= 260:
        return 0.25
    return 0.5


def easy_priority_score(record: Mapping[str, Any], seed: int) -> float:
    """Lower is easier. Keep localization positive-box dominant."""
    task = str(record.get("task") or "")
    tie = stable_unit(stable_key(record), seed) * 0.01
    if task == "counting":
        return {"0": 0.0, "1": 0.1, "2-3": 0.45, "4+": 1.0}.get(str(record.get("count_bin") or ""), 0.7) + tie
    if task == "localization":
        bbox_count = safe_int(record.get("bbox_count"))
        size = str(record.get("bbox_size_bin") or "")
        positive = 0.0 if bbox_count > 0 else 1.0
        size_score = {"large": 0.0, "medium": 0.1, "small": 0.65}.get(size, 0.8)
        count_score = 0.0 if bbox_count == 1 else 0.15 if bbox_count == 2 else 0.35 if bbox_count > 2 else 0.25
        return positive + size_score + count_score + tie
    if task == "recognition":
        yesno = 0.0 if answer_type(record) == "yesno" else 0.3
        positive = 0.0 if not record.get("no_object_answer") else 0.1
        return yesno + positive + text_length_bucket(record) + tie
    if task in {"background", "reasoning"}:
        return (0.0 if answer_type(record) == "yesno" else 0.25) + text_length_bucket(record) + tie
    return eval_difficulty_score(record, seed)


def selection_score(record: Mapping[str, Any], seed: int, difficulty_mode: str) -> float:
    if difficulty_mode == "easy":
        return easy_priority_score(record, seed)
    return eval_difficulty_score(record, seed)


def pool_is_better(new_score: float, old_score: float, difficulty_mode: str) -> bool:
    if difficulty_mode == "easy":
        return new_score < old_score
    return new_score > old_score


def sort_pool_items(items: list[tuple[float, str, dict[str, Any]]], difficulty_mode: str) -> list[tuple[float, str, dict[str, Any]]]:
    return sorted(items, key=lambda x: (x[0], x[1]), reverse=(difficulty_mode == "hard"))


def push_reservoir(
    pools: dict[tuple[str, str], list[tuple[float, str, dict[str, Any]]]],
    key: tuple[str, str],
    record: dict[str, Any],
    limit: int,
    seed: int,
    difficulty_mode: str,
) -> None:
    item = (selection_score(record, seed, difficulty_mode), stable_key(record), record)
    pool = pools[key]
    if len(pool) < limit:
        pool.append(item)
        if len(pool) == limit:
            pool.sort(key=lambda x: x[0], reverse=(difficulty_mode == "easy"))
    elif pool_is_better(item[0], pool[0][0], difficulty_mode):
        pool[0] = item
        pool.sort(key=lambda x: x[0], reverse=(difficulty_mode == "easy"))


def load_excluded_identities(paths: Sequence[str] | None, dataset_root: str) -> dict[str, set[str]]:
    image_root = dataset_image_root(dataset_root)
    excluded = {"original_ids": set(), "image_keys": set()}
    for path in paths or []:
        for record in read_jsonl(path):
            identities = collect_identity_keys(record, image_root=image_root)
            excluded["original_ids"].update(identities["original_ids"])
            excluded["image_keys"].update(identities["image_keys"])
    return excluded


def is_excluded(record: Mapping[str, Any], excluded: Mapping[str, set[str]], dataset_root: str) -> bool:
    if not excluded.get("original_ids") and not excluded.get("image_keys"):
        return False
    identities = collect_identity_keys(record, image_root=dataset_image_root(dataset_root))
    return bool(set(identities["original_ids"]) & excluded["original_ids"] or set(identities["image_keys"]) & excluded["image_keys"])


def describe(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "min": None, "p50": None, "p90": None, "max": None}
    ordered = sorted(values)
    def quantile(q: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
        return ordered[index]
    return {
        "n": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "min": ordered[0],
        "p50": quantile(0.5),
        "p90": quantile(0.9),
        "max": ordered[-1],
    }


def select_eval(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fields = set(args.fields or sorted(PAPER_FIELDS))
    image_root = args.image_root or dataset_image_root(args.dataset_root)
    candidate_limit = max(args.per_scene_task, args.per_scene_task * 6)
    pools: dict[tuple[str, str], list[tuple[float, str, dict[str, Any]]]] = defaultdict(list)
    excluded_identities = load_excluded_identities(args.exclude_jsonl, args.dataset_root)
    scanned = 0
    field_skipped = 0
    missing_skipped = 0
    excluded_skipped = 0
    for record in read_jsonl(args.qa_input):
        scanned += 1
        if args.limit and scanned > args.limit:
            break
        field = str(record.get("field") or "")
        if field not in fields:
            field_skipped += 1
            continue
        task = str(record.get("task") or "")
        scene = str(record.get("scene") or "")
        if task not in TASKS or scene not in SCENES:
            continue
        image_rel = str(record.get("image_rel") or "")
        if args.skip_missing_images and image_rel and not os.path.exists(long_path(os.path.join(image_root, image_rel))):
            missing_skipped += 1
            continue
        if is_excluded(record, excluded_identities, args.dataset_root):
            excluded_skipped += 1
            continue
        push_reservoir(pools, (scene, task), dict(record), candidate_limit, args.seed, args.difficulty_mode)
    rng = random.Random(args.seed)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    per_image: Counter[str] = Counter()
    cell_counts: Counter[tuple[str, str]] = Counter()
    shortages: dict[str, int] = {}
    for scene in SCENES:
        for task in TASKS:
            key = (scene, task)
            pool = [record for _score, _stable, record in sort_pool_items(pools.get(key, []), args.difficulty_mode)]
            ordered: list[dict[str, Any]] = []
            for start in range(0, len(pool), 10):
                chunk = pool[start:start + 10]
                rng.shuffle(chunk)
                ordered.extend(chunk)
            for record in ordered:
                if cell_counts[key] >= args.per_scene_task:
                    break
                rid = stable_key(record)
                image_rel = str(record.get("image_rel") or "")
                if rid in selected_ids or per_image[image_rel] >= args.max_per_image:
                    continue
                item = dict(record)
                item["image"] = os.path.normpath(os.path.join(image_root, image_rel))
                item["answer_type"] = answer_type(item)
                selected.append(item)
                selected_ids.add(rid)
                per_image[image_rel] += 1
                cell_counts[key] += 1
            if cell_counts[key] < args.per_scene_task:
                shortages[f"{scene}|{task}"] = args.per_scene_task - cell_counts[key]
    difficulty_scores = [eval_difficulty_score(record, args.seed) for record in selected]
    selection_scores = [selection_score(record, args.seed, args.difficulty_mode) for record in selected]
    count_bin_counts = Counter(str(record.get("count_bin")) for record in selected if record.get("count_bin") is not None)
    bbox_size_counts = Counter(str(record.get("bbox_size_bin")) for record in selected if record.get("bbox_size_bin") is not None)
    task_count_bin_counts = Counter(
        f"{record.get('task')}|{record.get('count_bin')}"
        for record in selected
        if record.get("count_bin") is not None
    )
    task_bbox_size_counts = Counter(
        f"{record.get('task')}|{record.get('bbox_size_bin')}"
        for record in selected
        if record.get("bbox_size_bin") is not None
    )
    localization_total = sum(1 for record in selected if record.get("task") == "localization")
    positive_localization = sum(1 for record in selected if record.get("task") == "localization" and safe_int(record.get("bbox_count")) > 0)
    no_object_localization = localization_total - positive_localization
    summary = {
        "qa_input": args.qa_input,
        "dataset_root": args.dataset_root,
        "image_root": image_root,
        "difficulty_mode": args.difficulty_mode,
        "per_scene_task": args.per_scene_task,
        "target_total": len(SCENES) * len(TASKS) * args.per_scene_task,
        "actual_total": len(selected),
        "unique_images": len({record.get("image_rel") for record in selected}),
        "max_per_image": args.max_per_image,
        "seed": args.seed,
        "scanned": scanned,
        "field_skipped": field_skipped,
        "missing_skipped": missing_skipped,
        "excluded_skipped": excluded_skipped,
        "exclude_jsonl": list(args.exclude_jsonl or []),
        "excluded_original_ids": len(excluded_identities["original_ids"]),
        "excluded_image_keys": len(excluded_identities["image_keys"]),
        "shortages": shortages,
        "task_counts": dict(Counter(str(record.get("task")) for record in selected)),
        "scene_counts": dict(Counter(str(record.get("scene")) for record in selected)),
        "scene_task_counts": {f"{scene}|{task}": count for (scene, task), count in sorted(cell_counts.items())},
        "answer_type_counts": dict(Counter(str(record.get("answer_type")) for record in selected)),
        "count_bin_counts": dict(sorted(count_bin_counts.items())),
        "bbox_size_bin_counts": dict(sorted(bbox_size_counts.items())),
        "task_count_bin_counts": dict(sorted(task_count_bin_counts.items())),
        "task_bbox_size_bin_counts": dict(sorted(task_bbox_size_counts.items())),
        "positive_localization": positive_localization,
        "no_object_localization": no_object_localization,
        "positive_localization_ratio": positive_localization / localization_total if localization_total else None,
        "eval_difficulty_score": describe(difficulty_scores),
        "selection_score": describe(selection_scores),
    }
    return selected, summary


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# Balanced Eval Set Summary", "",
        f"- QA input: {summary['qa_input']}", f"- Dataset root: {summary['dataset_root']}", f"- Image root: {summary['image_root']}",
        f"- Difficulty mode: {summary['difficulty_mode']}",
        f"- Target total: {summary['target_total']}", f"- Actual total: {summary['actual_total']}", f"- Unique images: {summary['unique_images']}",
        f"- Per scene-task: {summary['per_scene_task']}", f"- Max per image: {summary['max_per_image']}", f"- Shortage cells: {len(summary['shortages'])}", "",
    ]
    for title, key in [("Task Counts", "task_counts"), ("Scene Counts", "scene_counts"), ("Scene Task Counts", "scene_task_counts"), ("Answer Type Counts", "answer_type_counts"), ("Count Bin Counts", "count_bin_counts"), ("BBox Size Bin Counts", "bbox_size_bin_counts"), ("Task Count Bin Counts", "task_count_bin_counts"), ("Task BBox Size Bin Counts", "task_bbox_size_bin_counts"), ("Shortages", "shortages")]:
        lines.extend([f"## {title}", "", "| Key | Count |", "|---|---:|"])
        for name, count in summary.get(key, {}).items():
            lines.append(f"| {name} | {count} |")
        lines.append("")
    write_text(lines, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_output = eval_dir(LOCAL_OUTPUTS_ROOT)
    default_qa = os.path.join(LOCAL_OUTPUTS_ROOT, "evidence", "mits_evidence_qa.jsonl")
    parser = argparse.ArgumentParser(description="Build a scene-task balanced MITS eval set from zhData evidence QA JSONL.")
    parser.add_argument("--qa-input", default=default_qa)
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output-dir", default=default_output)
    parser.add_argument("--name", default="eval-balanced-1750")
    parser.add_argument("--per-scene-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260609)
    parser.add_argument("--field", action="append", dest="fields")
    parser.add_argument("--max-per-image", type=int, default=1)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--skip-missing-images", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Optional QA-record scan limit for smoke tests. 0 means no limit.")
    parser.add_argument("--difficulty-mode", choices=sorted(DIFFICULTY_MODES), default="hard")
    parser.add_argument("--exclude-jsonl", action="append", default=[], help="Eval/train JSONL whose images must be excluded. Repeatable.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_dir(args.output_dir)
    selected, summary = select_eval(args)
    prefix = os.path.join(args.output_dir, args.name)
    write_jsonl(selected, prefix + ".jsonl")
    write_json(summary, prefix + "_summary.json")
    write_summary_md(summary, prefix + "_summary.md")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
