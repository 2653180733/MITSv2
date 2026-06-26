"""Pascal VOC XML traffic evidence for MITS images."""

from __future__ import annotations

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean
from typing import Any

from zhdata.utils.io import ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_DATASET_ROOT, LOCAL_OUTPUTS_ROOT


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def image_rel_to_xml_path(dataset_root: str, image_rel: str) -> str:
    normalized = image_rel.replace("\\", "/")
    parts = normalized.split("/")
    if "images" in parts:
        last_images = len(parts) - 1 - parts[::-1].index("images")
        parts[last_images] = "xmls"
    filename = os.path.splitext(parts[-1])[0] + ".xml"
    parts[-1] = filename
    return os.path.join(dataset_root, "images", *parts)


def bbox_size_bin(area_ratio: float) -> str:
    if area_ratio < 0.01:
        return "small"
    if area_ratio < 0.08:
        return "medium"
    return "large"


def parse_int_text(node: ET.Element | None, default: int = 0) -> int:
    if node is None or node.text is None:
        return default
    try:
        return int(float(node.text.strip()))
    except ValueError:
        return default


def parse_xml_file(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        return {
            "has_xml": False,
            "xml_path": path,
            "object_count": 0,
            "object_classes": [],
            "class_counts": {},
            "bbox_count": 0,
            "small_bbox_count": 0,
            "medium_bbox_count": 0,
            "large_bbox_count": 0,
            "multi_object": False,
            "difficult_count": 0,
            "truncated_count": 0,
            "bbox_area_ratio_mean": 0.0,
            "bbox_area_ratio_min": 0.0,
            "bbox_area_ratio_max": 0.0,
        }

    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        item = parse_xml_file("")
        item["has_xml"] = False
        item["xml_path"] = path
        item["xml_parse_error"] = True
        return item

    width = max(parse_int_text(root.find("./size/width"), 0), 1)
    height = max(parse_int_text(root.find("./size/height"), 0), 1)
    image_area = float(width * height)

    classes: list[str] = []
    area_ratios: list[float] = []
    size_counts: Counter[str] = Counter()
    difficult_count = 0
    truncated_count = 0
    bbox_count = 0

    for obj in root.findall("object"):
        name = (obj.findtext("name") or "unknown").strip().lower()
        classes.append(name)
        difficult_count += 1 if parse_int_text(obj.find("difficult"), 0) else 0
        truncated_count += 1 if parse_int_text(obj.find("truncated"), 0) else 0
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        xmin = parse_int_text(bbox.find("xmin"), 0)
        ymin = parse_int_text(bbox.find("ymin"), 0)
        xmax = parse_int_text(bbox.find("xmax"), 0)
        ymax = parse_int_text(bbox.find("ymax"), 0)
        box_w = max(0, xmax - xmin)
        box_h = max(0, ymax - ymin)
        if box_w == 0 or box_h == 0:
            continue
        bbox_count += 1
        ratio = (box_w * box_h) / image_area
        area_ratios.append(ratio)
        size_counts[bbox_size_bin(ratio)] += 1

    class_counts = Counter(classes)
    return {
        "has_xml": True,
        "xml_path": path,
        "xml_width": width,
        "xml_height": height,
        "object_count": len(classes),
        "object_classes": sorted(class_counts),
        "class_counts": dict(sorted(class_counts.items())),
        "bbox_count": bbox_count,
        "small_bbox_count": int(size_counts["small"]),
        "medium_bbox_count": int(size_counts["medium"]),
        "large_bbox_count": int(size_counts["large"]),
        "multi_object": bbox_count > 1,
        "difficult_count": difficult_count,
        "truncated_count": truncated_count,
        "bbox_area_ratio_mean": round(mean(area_ratios), 8) if area_ratios else 0.0,
        "bbox_area_ratio_min": round(min(area_ratios), 8) if area_ratios else 0.0,
        "bbox_area_ratio_max": round(max(area_ratios), 8) if area_ratios else 0.0,
    }


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    weight = pos - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def log_norm(value: float, p95: float) -> float:
    if p95 <= 0:
        return 0.0
    return clamp01(math.log1p(max(value, 0.0)) / math.log1p(p95))


def add_xml_scores(records: list[dict[str, Any]]) -> None:
    object_p95 = max(percentile([float(r.get("object_count") or 0) for r in records], 0.95), 1.0)
    class_p95 = max(percentile([float(len(r.get("object_classes") or [])) for r in records], 0.95), 1.0)
    bbox_class_p95 = class_p95
    bbox_p95 = max(percentile([float(r.get("bbox_count") or 0) for r in records], 0.95), 1.0)
    small_p95 = max(percentile([float(r.get("small_bbox_count") or 0) for r in records], 0.95), 1.0)

    for record in records:
        object_count = float(record.get("object_count") or 0)
        bbox_count = float(record.get("bbox_count") or 0)
        unique_classes = float(len(record.get("object_classes") or []))
        difficult = float(record.get("difficult_count") or 0)
        truncated = float(record.get("truncated_count") or 0)

        object_presence = log_norm(object_count, object_p95)
        object_diversity = log_norm(unique_classes, class_p95)
        has_bbox = 1.0 if bbox_count > 0 else 0.0
        small_bbox_score = log_norm(float(record.get("small_bbox_count") or 0), small_p95)
        multi_object_score = log_norm(bbox_count, bbox_p95)
        bbox_class_diversity = log_norm(unique_classes, bbox_class_p95)
        grounding_richness = clamp01(
            0.35 * has_bbox
            + 0.25 * small_bbox_score
            + 0.20 * multi_object_score
            + 0.20 * bbox_class_diversity
        )
        counting_support = log_norm(object_count, object_p95)
        annotation_quality = 1.0 if object_count <= 0 else clamp01(1.0 - ((difficult + truncated) / max(object_count, 1.0)))
        xml_score = clamp01(
            0.25 * object_presence
            + 0.20 * object_diversity
            + 0.30 * grounding_richness
            + 0.20 * counting_support
            + 0.05 * annotation_quality
        )
        record["xml_traffic_score_components"] = {
            "object_presence": round(object_presence, 6),
            "object_diversity": round(object_diversity, 6),
            "grounding_richness": round(grounding_richness, 6),
            "counting_support": round(counting_support, 6),
            "annotation_quality": round(annotation_quality, 6),
        }
        record["xml_traffic_score"] = round(xml_score, 6)


def build_xml_evidence(args: argparse.Namespace) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for idx, record in enumerate(read_jsonl(args.input), start=1):
        if args.limit and idx > args.limit:
            break
        item = dict(record)
        image_rel = str(item.get("image_rel") or "")
        xml_path = image_rel_to_xml_path(args.dataset_root, image_rel) if image_rel else ""
        item["xml_evidence"] = parse_xml_file(xml_path)
        item.update(item["xml_evidence"])
        records.append(item)

    add_xml_scores(records)
    write_records(records, args.output)
    summary = summarize(records, args)
    write_json(summary, args.summary_json)
    write_summary_md(summary, args.summary_md)
    return summary


def write_records(records: Iterable[Mapping[str, Any]], path: str) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def describe(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "min": min(values),
        "mean": mean(values),
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p95": percentile(ordered, 0.95),
        "max": max(values),
    }


def summarize(records: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    classes: Counter[str] = Counter()
    bbox_sizes: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()
    has_xml = 0
    for record in records:
        has_xml += 1 if record.get("has_xml") else 0
        scene_counts[str(record.get("scene") or "unknown")] += 1
        classes.update(str(name) for name in (record.get("object_classes") or []))
        bbox_sizes["small"] += int(record.get("small_bbox_count") or 0)
        bbox_sizes["medium"] += int(record.get("medium_bbox_count") or 0)
        bbox_sizes["large"] += int(record.get("large_bbox_count") or 0)
    scores = [float(record.get("xml_traffic_score") or 0.0) for record in records]
    return {
        "input": args.input,
        "output": args.output,
        "dataset_root": args.dataset_root,
        "records": len(records),
        "has_xml": has_xml,
        "missing_xml": len(records) - has_xml,
        "xml_has_rate": round(has_xml / len(records), 6) if records else 0.0,
        "scene_counts": dict(sorted(scene_counts.items())),
        "top_object_classes": dict(classes.most_common(30)),
        "bbox_size_counts": dict(sorted(bbox_sizes.items())),
        "object_count": describe([float(record.get("object_count") or 0) for record in records]),
        "bbox_count": describe([float(record.get("bbox_count") or 0) for record in records]),
        "xml_traffic_score": describe(scores),
    }


def write_summary_md(summary: Mapping[str, Any], path: str) -> None:
    score = summary["xml_traffic_score"]
    lines = [
        "# XML Traffic Evidence Summary",
        "",
        f"- Input: {summary['input']}",
        f"- Output: {summary['output']}",
        f"- Records: {summary['records']}",
        f"- XML has rate: {summary['xml_has_rate']}",
        f"- Missing XML: {summary['missing_xml']}",
        "",
        "## XMLTrafficScore",
        "",
        "| Min | Mean | P50 | P90 | P95 | Max |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {score['min']:.6f} | {score['mean']:.6f} | {score['p50']:.6f} | {score['p90']:.6f} | {score['p95']:.6f} | {score['max']:.6f} |",
        "",
        "## BBox Size Counts",
        "",
        "| Size | Count |",
        "|---|---:|",
    ]
    for key, value in summary.get("bbox_size_counts", {}).items():
        lines.append(f"| {key} | {value} |")
    write_text(lines, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_input = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "image_visual_typicality.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "image_xml_evidence.jsonl")
    default_summary_json = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "image_xml_evidence_summary.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "image_xml_evidence_summary.md")
    parser = argparse.ArgumentParser(description="Build XML traffic evidence for candidate image records.")
    parser.add_argument("--input", default=default_input)
    parser.add_argument("--dataset-root", default=LOCAL_DATASET_ROOT)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-json", default=default_summary_json)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = build_xml_evidence(args)
    print(json.dumps({
        "records": summary["records"],
        "xml_has_rate": summary["xml_has_rate"],
        "output": summary["output"],
        "summary_json": args.summary_json,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
