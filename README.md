# MITSv2

MITSv2 contains the zhData research code for cost-aware multimodal traffic VLM data selection and training.

The current project goal is to support a Q2-level SCI paper with reproducible image-level and QA-level data selection under realistic single 48GB GPU constraints.

## Layout

- `zhData/`: source code, scripts, and configs for the zhData method.
- `reference/`: lightweight reference notes/code snapshots used during method design.
- `zhData_outputs/`: generated indexes, features, selected subsets, logs, and training data. This directory is ignored by git.
- `zhData_train/`: local training outputs. This directory is ignored by git.

## Main Workflow

1. Build MITS evidence index.
2. Build a fixed balanced evaluation set.
3. Build candidate image pool with eval exclusion.
4. Compute traffic evidence and visual diversity.
5. Select 15% images.
6. Select QA records with QAScore.
7. Export image-level multi-turn ShareGPT data.
8. Train Qwen2.5-VL with QLoRA and SwanLab on AutoDL.

Generated data and model outputs should stay outside git.

