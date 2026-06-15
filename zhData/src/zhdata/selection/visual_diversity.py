"""Visual clustering and typicality scoring for zhData image selection."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

import numpy as np

from zhdata.utils.io import ensure_dir, ensure_parent, read_jsonl, write_json, write_text
from zhdata.utils.paths import LOCAL_OUTPUTS_ROOT


def list_feature_files(features_dir: str) -> list[str]:
    files = [
        os.path.join(features_dir, name)
        for name in os.listdir(features_dir)
        if name.startswith("features_") and name.endswith(".npz")
    ]
    return sorted(files)


def load_feature_matrix(features_dir: str) -> tuple[np.ndarray, list[str], list[str], list[int]]:
    matrices: list[np.ndarray] = []
    keys: list[str] = []
    image_rels: list[str] = []
    ids: list[int] = []
    for path in list_feature_files(features_dir):
        data = np.load(path, allow_pickle=True)
        matrices.append(data["features"].astype("float32"))
        keys.extend(str(item) for item in data["keys"].tolist())
        image_rels.extend(str(item) for item in data["image_rels"].tolist())
        ids.extend(int(item) for item in data["ids"].tolist())
    if not matrices:
        raise FileNotFoundError(f"No features_*.npz files found in {features_dir}")
    features = np.concatenate(matrices, axis=0)
    return l2_normalize(features), keys, image_rels, ids


def l2_normalize(features: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return (features / np.maximum(norms, eps)).astype("float32")


def minmax(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values.astype("float32")
    low = float(np.min(values))
    high = float(np.max(values))
    if high <= low:
        return np.ones_like(values, dtype="float32")
    return ((values - low) / (high - low)).astype("float32")


def cluster_features(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from sklearn.cluster import MiniBatchKMeans
    except ImportError as exc:
        raise SystemExit("Missing dependency: scikit-learn is required for clustering.") from exc

    features, keys, image_rels, ids = load_feature_matrix(args.features_dir)
    n_images = features.shape[0]
    n_clusters = args.n_clusters or max(2, round(math.sqrt(n_images)))
    n_clusters = min(n_clusters, n_images)
    ensure_dir(args.output_dir)

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=args.batch_size,
        random_state=args.seed,
        n_init=args.n_init,
        verbose=args.verbose,
    )
    labels = kmeans.fit_predict(features)
    centers = l2_normalize(kmeans.cluster_centers_.astype("float32"))

    labels_path = os.path.join(args.output_dir, "visual_clusters.npz")
    np.savez_compressed(
        labels_path,
        labels=labels.astype("int32"),
        centers=centers,
        keys=np.array(keys, dtype=object),
        image_rels=np.array(image_rels, dtype=object),
        ids=np.array(ids, dtype=np.int64),
    )
    counts = Counter(int(label) for label in labels)
    summary = {
        "features_dir": args.features_dir,
        "output_dir": args.output_dir,
        "labels_path": labels_path,
        "n_images": n_images,
        "feature_dim": int(features.shape[1]),
        "n_clusters": int(n_clusters),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "cluster_size": {
            "min": min(counts.values()) if counts else 0,
            "mean": mean(counts.values()) if counts else 0.0,
            "max": max(counts.values()) if counts else 0,
        },
    }
    summary_path = args.summary_json or os.path.join(args.output_dir, "visual_clusters_summary.json")
    write_json(summary, summary_path)
    return summary


def load_clusters(cluster_dir: str) -> tuple[np.ndarray, list[str], list[str], list[int]]:
    path = os.path.join(cluster_dir, "visual_clusters.npz")
    data = np.load(path, allow_pickle=True)
    return (
        data["labels"].astype("int32"),
        [str(item) for item in data["keys"].tolist()],
        [str(item) for item in data["image_rels"].tolist()],
        [int(item) for item in data["ids"].tolist()],
    )


def compute_typicality_scores(features: np.ndarray, labels: np.ndarray, knn: int) -> np.ndarray:
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        raise SystemExit("Missing dependency: scikit-learn is required for kNN typicality.") from exc

    scores = np.zeros(features.shape[0], dtype="float32")
    for cluster_id in sorted(set(int(label) for label in labels)):
        idx = np.where(labels == cluster_id)[0]
        cluster_features = features[idx]
        if len(idx) <= 1:
            scores[idx] = 1.0
            continue
        n_neighbors = min(knn + 1, len(idx))
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
        nn.fit(cluster_features)
        distances, _ = nn.kneighbors(cluster_features)
        similarities = 1.0 - distances[:, 1:]
        scores[idx] = similarities.mean(axis=1).astype("float32")
    return minmax(scores)


def compute_visual_typicality(args: argparse.Namespace) -> dict[str, Any]:
    features, feature_keys, feature_image_rels, feature_ids = load_feature_matrix(args.features_dir)
    labels, cluster_keys, cluster_image_rels, cluster_ids = load_clusters(args.cluster_dir)
    if len(labels) != len(feature_keys):
        raise ValueError(f"Cluster label count {len(labels)} does not match feature count {len(feature_keys)}")
    if feature_keys != cluster_keys:
        raise ValueError("Feature key order does not match cluster key order.")

    typicality = compute_typicality_scores(features, labels, args.knn)
    by_key = {
        key: {
            "visual_cluster": int(labels[index]),
            "visual_typicality": round(float(typicality[index]), 6),
            "feature_index": index,
        }
        for index, key in enumerate(feature_keys)
    }

    ensure_parent(args.output)
    total = 0
    missing_features = 0
    cluster_counts: Counter[int] = Counter()
    typicality_values: list[float] = []
    with open(args.output, "w", encoding="utf-8") as handle:
        for record in read_jsonl(args.input):
            key = str(record.get("original_id") or record.get("image_rel") or record.get("id") or "")
            visual = by_key.get(key)
            if visual is None:
                missing_features += 1
                if not args.skip_missing_features:
                    raise KeyError(f"Missing visual feature for record key: {key}")
                continue
            item = dict(record)
            item.update(visual)
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            total += 1
            cluster_counts[int(visual["visual_cluster"])] += 1
            typicality_values.append(float(visual["visual_typicality"]))

    summary = {
        "input": args.input,
        "features_dir": args.features_dir,
        "cluster_dir": args.cluster_dir,
        "output": args.output,
        "records_written": total,
        "missing_features": missing_features,
        "knn": args.knn,
        "feature_records": len(feature_keys),
        "cluster_records": len(cluster_keys),
        "typicality": describe_float(typicality_values),
        "cluster_count": len(cluster_counts),
        "cluster_size": describe_int(list(cluster_counts.values())),
    }
    write_json(summary, args.summary_json)
    write_typicality_summary_md(summary, args.summary_md)
    return summary


def describe_float(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.array(values, dtype="float64")
    return {
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
    }


def describe_int(values: Sequence[int]) -> dict[str, float]:
    return describe_float([float(value) for value in values])


def write_typicality_summary_md(summary: Mapping[str, Any], path: str) -> None:
    stats = summary["typicality"]
    lines = [
        "# Visual Typicality Summary",
        "",
        f"- Input: {summary['input']}",
        f"- Output: {summary['output']}",
        f"- Records written: {summary['records_written']}",
        f"- Missing features: {summary['missing_features']}",
        f"- Clusters: {summary['cluster_count']}",
        f"- kNN: {summary['knn']}",
        "",
        "| Score | Min | Mean | P50 | P90 | P95 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| visual_typicality | {stats['min']:.6f} | {stats['mean']:.6f} | {stats['p50']:.6f} | {stats['p90']:.6f} | {stats['p95']:.6f} | {stats['max']:.6f} |",
    ]
    write_text(lines, path)


def parse_cluster_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_features_dir = os.path.join(LOCAL_OUTPUTS_ROOT, "features", "dinov2")
    default_output_dir = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "visual")
    parser = argparse.ArgumentParser(description="Cluster zhData DINOv2 features with MiniBatchKMeans.")
    parser.add_argument("--features-dir", default=default_features_dir)
    parser.add_argument("--output-dir", default=default_output_dir)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--n-clusters", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args(argv)


def parse_typicality_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_features_dir = os.path.join(LOCAL_OUTPUTS_ROOT, "features", "dinov2")
    default_cluster_dir = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "visual")
    default_input = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "image_traffic_evidence.jsonl")
    default_output = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "images", "image_visual_typicality.jsonl")
    default_summary_json = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "image_visual_typicality_summary.json")
    default_summary_md = os.path.join(LOCAL_OUTPUTS_ROOT, "selection", "summaries", "image_visual_typicality_summary.md")
    parser = argparse.ArgumentParser(description="Compute within-cluster visual typicality for zhData images.")
    parser.add_argument("--features-dir", default=default_features_dir)
    parser.add_argument("--cluster-dir", default=default_cluster_dir)
    parser.add_argument("--input", default=default_input)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--summary-json", default=default_summary_json)
    parser.add_argument("--summary-md", default=default_summary_md)
    parser.add_argument("--knn", type=int, default=20)
    parser.add_argument("--skip-missing-features", action="store_true")
    return parser.parse_args(argv)


def cluster_main(argv: Sequence[str] | None = None) -> None:
    args = parse_cluster_args(argv)
    summary = cluster_features(args)
    print(json.dumps({
        "n_images": summary["n_images"],
        "n_clusters": summary["n_clusters"],
        "labels_path": summary["labels_path"],
    }, ensure_ascii=False, indent=2))


def typicality_main(argv: Sequence[str] | None = None) -> None:
    args = parse_typicality_args(argv)
    summary = compute_visual_typicality(args)
    print(json.dumps({
        "records_written": summary["records_written"],
        "missing_features": summary["missing_features"],
        "output": summary["output"],
        "summary_json": args.summary_json,
    }, ensure_ascii=False, indent=2))
