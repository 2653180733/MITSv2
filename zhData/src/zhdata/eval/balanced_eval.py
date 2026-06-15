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

from zhdata.utils.io import ensure_dir, long_path, read_jsonl, write_json, write_jsonl, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT, eval_dir, image_root as dataset_image_root

TASKS = ["background", "recognition", "counting", "localization", "reasoning"]
SCENES = ["accident", "construction", "firesmoke", "jam", "person_vehicle", "spill", "weather"]
PAPER_FIELDS = {"foregroundqa", "backgroundqa"}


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


def push_reservoir(pools: dict[tuple[str, str], list[tuple[float, str, dict[str, Any]]]], key: tuple[str, str], record: dict[str, Any], limit: int, seed: int) -> None:
    item = (eval_difficulty_score(record, seed), stable_key(record), record)
    pool = pools[key]
    if len(pool) < limit:
        pool.append(item)
        if len(pool) == limit:
            pool.sort(key=lambda x: x[0])
    elif item[0] > pool[0][0]:
        pool[0] = item
        pool.sort(key=lambda x: x[0])


def select_eval(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fields = set(args.fields or sorted(PAPER_FIELDS))
    image_root = args.image_root or dataset_image_root(args.dataset_root)
    candidate_limit = max(args.per_scene_task, args.per_scene_task * 6)
    pools: dict[tuple[str, str], list[tuple[float, str, dict[str, Any]]]] = defaultdict(list)
    scanned = 0
    field_skipped = 0
    missing_skipped = 0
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
        push_reservoir(pools, (scene, task), dict(record), candidate_limit, args.seed)
    rng = random.Random(args.seed)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    per_image: Counter[str] = Counter()
    cell_counts: Counter[tuple[str, str]] = Counter()
    shortages: dict[str, int] = {}
    for scene in SCENES:
        for task in TASKS:
            key = (scene, task)
            pool = [record for _score, _stable, record in sorted(pools.get(key, []), key=lambda x: x[0], reverse=True)]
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
    summary = {
        "qa_input": args.qa_input,
        "dataset_root": args.dataset_root,
        "image_root": image_root,
        "per_scene_task": args.per_scene_task,
        "target_total": len(SCENES) * len(TASKS) * args.per_scene_task,
        "actual_total": len(selected),
        "unique_images": len({record.get("image_rel") for record in selected}),
        "max_per_image": args.max_per_image,
        "seed": args.seed,
        "scanned": scanned,
        "field_skipped": field_skipped,
        "missing_skipped": missing_skipped,
        "shortages": shortages,
        "task_counts": dict(Counter(str(record.get("task")) for record in selected)),
        "scene_counts": dict(Counter(str(record.get("scene")) for record in selected)),
        "scene_task_counts": {f"{scene}|{task}": count for (scene, task), count in sorted(cell_counts.items())},
        "answer_type_counts": dict(Counter(str(record.get("answer_type")) for record in selected)),
    }
    return selected, summary


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    lines = [
        "# Balanced Eval Set Summary", "",
        f"- QA input: {summary['qa_input']}", f"- Dataset root: {summary['dataset_root']}", f"- Image root: {summary['image_root']}",
        f"- Target total: {summary['target_total']}", f"- Actual total: {summary['actual_total']}", f"- Unique images: {summary['unique_images']}",
        f"- Per scene-task: {summary['per_scene_task']}", f"- Max per image: {summary['max_per_image']}", f"- Shortage cells: {len(summary['shortages'])}", "",
    ]
    for title, key in [("Task Counts", "task_counts"), ("Scene Counts", "scene_counts"), ("Scene Task Counts", "scene_task_counts"), ("Answer Type Counts", "answer_type_counts"), ("Shortages", "shortages")]:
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