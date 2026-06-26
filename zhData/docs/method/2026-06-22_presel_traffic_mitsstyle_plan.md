# PreSel-Traffic Core + MITS-Style Training Plan

This document records the current paper-facing zhData direction.

## Goal

Use a PreSel-style data-driven selection algorithm to choose a 10%-15% traffic
semantic core subset from MITS, then train with a MITS-style caption + QA recipe.
The target claim is not "we tuned a test set", but:

```text
15% selected data can approach full-data traffic adaptation performance.
```

The formal target metric is:

```text
Rel_task = CoreSubsetScore_task / FullDataScore_task * 100
Rel_avg = mean(Rel_task over five MITS tasks)
```

## Implemented Local Pipeline

1. Build an eval-clean candidate pool:

```powershell
cd D:\Code\PyCode\MITS\MITSv2\zhData

python scripts\selection\build_presel_traffic_candidate_pool.py `
  --qa-input D:\Code\PyCode\MITS\MITSv2\zhData_outputs\evidence\mits_evidence_qa.jsonl `
  --caption-input D:\Code\PyCode\MITS\MITSv2\zhData_outputs\evidence\mits_evidence_index.jsonl `
  --dataset-root D:\Code\PyCode\multi_traffic\src\data\archives\dataset `
  --exclude-jsonl D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-1750.jsonl `
  --exclude-jsonl D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-easy-1750.jsonl `
  --require-images
```

2. Build the 5% reference set:

```powershell
python scripts\selection\build_presel_traffic_reference_set.py `
  --ratio 0.05
```

3. Until true IRS loss is computed on AutoDL, write a uniform fallback:

```powershell
python scripts\selection\write_uniform_presel_task_importance.py
```

4. Select core15 images:

```powershell
python scripts\selection\select_presel_traffic_core.py `
  --ratio 0.15 `
  --feature-input D:\Code\PyCode\MITS\MITSv2\zhData_outputs\features\dinov2 `
  --cluster-input D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\visual
```

5. Build MITS-style training data:

```powershell
python scripts\selection\build_presel_traffic_mitsstyle_train.py `
  --selected-images D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\images\selected_images_presel_traffic_core15.jsonl `
  --max-qa-per-image 64
```

Only upload this file for AutoDL training:

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata-presel-traffic-core15-mitsstyle_sharegpt_autodl.json
```

AutoDL target:

```text
/root/autodl-tmp/data/zhdata_outputs/selection/qa/zhdata-presel-traffic-core15-mitsstyle_sharegpt_autodl.json
```

## Training Command

```bash
cd /root/autodl-tmp/MITS

MODEL_SIZE=3b \
MODEL_PATH=/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct \
TRAIN_DATASET=/root/autodl-tmp/data/zhdata_outputs/selection/qa/zhdata-presel-traffic-core15-mitsstyle_sharegpt_autodl.json \
RUN_NAME=zhdata_presel_traffic_core15_mitsstyle_3b_qlora \
TRAIN_OUTPUT_DIR=/root/autodl-tmp/data/zhdata_train/zhdata_presel_traffic_core15_mitsstyle_3b_qlora \
NUM_TRAIN_EPOCHS=2 \
MAX_PIXELS=2073600 \
MAX_LENGTH=4096 \
LEARNING_RATE=1e-4 \
LORA_RANK=16 \
LORA_ALPHA=32 \
SAVE_STEPS=300 \
SAVE_TOTAL_LIMIT=5 \
bash MITSv2/zhData/scripts/train/run_zhdata_qlora_swanlab.sh
```

If 48GB OOM, reduce `MAX_LENGTH` first, then `MAX_PIXELS=1048576`. Record the
fallback in the experiment summary.

## Important Method Constraints

- Formal eval sets must be frozen before model evaluation.
- A demo-success set can be built for visual presentation, but it is not a
  formal benchmark and must not enter the paper's main tables.
- Qwen2.5-VL localization answers are converted to absolute pixel coordinates
  in the MITS-style export while preserving normalized boxes in metadata.
- True `Rel.(%)` needs a full-data model trained under the same recipe, or an
  official full-data model accepted as the denominator.
