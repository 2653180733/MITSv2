# 2026-06-16 zhData Train16 Training Format and Smoke Summary

## Background

The current paper goal is to make zhData defensible as a cost-aware high-quality data selection method for MITS traffic VLM fine-tuning. The previous single-QA training format had a serious cost problem:

- `zhdata15-qascore-300k_sharegpt_autodl.json` used `1 QA = 1 training sample`.
- 300,000 QA records became about `300000 / 16 = 18,750` optimizer steps.
- This contradicted the intended paper claim: use selected high-quality image data to reduce training cost while approaching the effect of larger/full training.

The fix was to switch the main training format to image-level multi-turn ShareGPT:

- `1 image = 1 multi-turn training sample`.
- Each selected image keeps a bounded number of high-scoring QA turns.
- The main variant is now `train16`: at most 16 QA turns per image.

This preserves the zhData story: `15% image selection + per-image QA budget + QAScore ranking`.

## Implemented Changes

Modified code:

- `D:\Code\PyCode\MITS\MITSv2\zhData\src\zhdata\train\grouped_sharegpt.py`
- `D:\Code\PyCode\MITS\MITSv2\zhData\scripts\train\run_zhdata_qlora_swanlab.sh`

Main changes:

- Added train variants:
  - `train8`
  - `train16`
  - `train24`
- Default training variant is `train16`.
- Default grouped ShareGPT output is now:

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata15-qascore-train16_sharegpt_autodl.json
```

- The AutoDL image root is preserved in exported JSON:

```text
/root/autodl-tmp/data/dataset/images
```

- QA turns are sorted by task priority:

```text
recognition -> counting -> localization -> reasoning -> background
```

- Within the same task, QA records are sorted by `qa_score` descending.
- Added a text-length guard:

```text
max_conversation_chars = 12000
```

This does not lower image resolution. It only prevents extremely long multi-turn text from producing pathological training samples.

- The ShareGPT item meta now keeps reproducibility information:
  - `qa_ids`
  - `qa_scores`
  - `task_counts`
  - `mean_qa_score`
  - `image_score`

## Train16 Dataset Statistics

Generated file:

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata15-qascore-train16_sharegpt_autodl.json
```

Summary file:

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\summaries\zhdata15-qascore-train16_summary.json
```

Key statistics:

| Metric | Value |
|---|---:|
| Source images | 24,312 |
| Grouped samples | 24,312 |
| Total QA turns | 300,000 |
| Max QA turns per image | 16 |
| Mean QA turns per image | 12.34 |
| P50 QA turns per image | 16 |
| P90 QA turns per image | 16 |
| P95 QA turns per image | 16 |
| Estimated optimizer steps | 1,520 |
| Dropped empty groups | 0 |
| Skipped by char budget | 0 |

Task distribution:

| Task | QA Count |
|---|---:|
| recognition | 63,000 |
| counting | 66,000 |
| localization | 66,000 |
| reasoning | 75,000 |
| background | 30,000 |

Scene image distribution:

| Scene | Image Count |
|---|---:|
| accident | 4,845 |
| construction | 3,320 |
| firesmoke | 2,557 |
| jam | 1,167 |
| person_vehicle | 7,202 |
| spill | 3,080 |
| weather | 2,141 |

This confirms that the training cost is now controlled by selected image count rather than flat QA count.

## Smoke Training Results

Smoke logs analyzed:

- `20260615_232515_train_zhdata15_qascore_train16_3b_qlora_smoke.log`
- `20260615_233100_train_zhdata15_qascore_train16_7b_qlora_smoke.log`

Both smoke runs used:

```text
/root/autodl-tmp/data/zhdata_outputs/selection/qa/zhdata15-qascore-train16_sharegpt_autodl.json
```

Swift confirmed:

```text
train_dataset num_rows: 24312
```

This proves the new image-level train16 format was actually used.

### 3B Smoke

Model:

```text
/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct
```

Result:

| Metric | Value |
|---|---:|
| Exit code | 0 |
| Max steps | 20 |
| Runtime | 284 s |
| Train speed | 14.09 s/it |
| Memory | 46.05 GiB |
| Train loss | 0.6658 |
| Final logged loss | 0.5969 |
| Final token_acc | 0.8104 |

Loss decreased from `0.8927` to `0.5969`, and token accuracy increased from `0.7457` to `0.8104`.

### 7B Smoke

Model:

```text
/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct
```

Result:

| Metric | Value |
|---|---:|
| Exit code | 0 |
| Max steps | 10 |
| Runtime | 206.1 s |
| Train speed | 20.36 s/it |
| Memory | 45.52 GiB |
| Train loss | 0.7662 |
| Final logged loss | 0.6957 |
| Final token_acc | 0.7854 |

Loss decreased from `1.03` to `0.6957`, and token accuracy increased from `0.7374` to `0.7854`.

No `image not found`, Windows path, CUDA OOM, or training crash was observed.

## Time Estimate

With `train16`, full training is about:

```text
24312 / 16 = 1520 optimizer steps
```

Estimated full one-epoch runtime:

| Model | Smoke Speed | Estimated Runtime |
|---|---:|---:|
| 3B | 14.09 s/it | about 6-7 h |
| 7B | 20.36 s/it | about 9-10 h |

The 7B runtime is now acceptable for the paper workflow and much closer to the old successful 20% train32 experiment than the single-QA 300k format.

## Current Decision

The user decided to skip the 3B proxy run and directly train the 7B model.

Recommended 7B main training command:

```bash
cd /root/autodl-tmp/MITS

MODEL_SIZE=7b \
TRAIN_VARIANT=train16 \
NUM_TRAIN_EPOCHS=1 \
SAVE_STEPS=200 \
SAVE_TOTAL_LIMIT=3 \
bash MITSv2/zhData/scripts/train/run_zhdata_qlora_swanlab.sh
```

Expected output directory:

```text
/root/autodl-tmp/data/zhdata_train/zhdata15_qascore_train16_7b_qlora
```

Expected log directory:

```text
/root/autodl-tmp/data/zhdata_outputs/train/logs
```

## Notes for Paper and Experiment Design

This change is important for the Q2 paper story:

- The method is no longer just selecting QA records.
- The training budget is controlled at image level, which matches the claim of reducing visual data cost.
- QA selection remains useful as a per-image supervision budget allocation strategy.
- The train16 format is a practical compromise between:
  - preserving multi-task supervision,
  - avoiding excessive optimizer steps,
  - staying within 48GB AutoDL memory,
  - keeping image resolution unchanged.

The current main claim should be phrased as:

```text
zhData selects a compact image subset and assigns a bounded high-value QA supervision budget per image, reducing multimodal fine-tuning cost while retaining task and scene coverage.
```

## Next Steps

1. Run the 7B `train16` main training.
2. After training completes, collect:
   - final `logging.jsonl`
   - SwanLab curves
   - checkpoint path
   - training runtime
   - peak memory
3. Run fixed eval set inference.
4. Compare against:
   - old random20 baseline
   - old targeted/TEG baseline if available
   - zhData 3B or 7B ablations if budget allows
5. Write the result table around:
   - accuracy or task score,
   - training time,
   - selected image ratio,
   - QA budget,
   - cost-performance tradeoff.
