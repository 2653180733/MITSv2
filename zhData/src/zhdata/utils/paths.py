"""Path defaults and image path helpers for local and AutoDL runs."""

from __future__ import annotations

import os

LOCAL_DATASET_ROOT = r"D:\Code\PyCode\multi_traffic\src\data\archives\dataset"
LOCAL_OUTPUTS_ROOT = r"D:\Code\PyCode\MITS\MITSv2\zhData_outputs"
AUTODL_DATASET_ROOT = "/root/autodl-tmp/data/dataset"
AUTODL_OUTPUTS_ROOT = "/root/autodl-tmp/data/zhdata_outputs"


def image_root(dataset_root: str) -> str:
    return os.path.join(dataset_root, "images")


def image_abs_path(dataset_root: str, image_rel: str) -> str:
    return os.path.normpath(os.path.join(image_root(dataset_root), image_rel))


def evidence_dir(outputs_root: str) -> str:
    return os.path.join(outputs_root, "evidence")


def eval_dir(outputs_root: str) -> str:
    return os.path.join(outputs_root, "eval")