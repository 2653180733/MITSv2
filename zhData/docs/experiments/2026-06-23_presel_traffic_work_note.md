# 2026-06-23 工作笔记：PreSel-Traffic Core + MITS-Style Training

## 今日目标

今天的核心目标是把前几轮偏人工调参的 Auto3 路线收束为一条更适合论文写作的主线：

```text
基于 PreSel 的数据驱动筛选思想，从 MITS 大规模交通数据中选择 10%-15% 核心子集；
再尽量复刻 MITS 原论文的 caption + QA 五任务训练流程；
最后用 frozen MITS hard/easy/clean eval 和公共 benchmark 评估是否达到 full-data 97%+ 相对效果。
```

这条路线的关键变化是：不再只盯着 recognition/counting/localization 三个自动任务刷分，而是回到“核心子集选择能否接近全量训练效果”的论文主问题。

## 重要结论

- 当前训练策略和 MITS 原论文并不完全一致。
- MITS 原论文训练使用五任务数据，并强调 `optimized captions + QA`。
- Qwen2/Qwen2.5-VL 的 localization 训练需要把 normalized bbox 转为绝对像素坐标。
- 我们当前单卡 48GB AutoDL 条件下更适合写作成 `resource-constrained QLoRA reproduction`，不能声称完全复刻 16x H100 的 MITS 原训练。
- 正式论文评估集不能根据模型答对与否后验筛选。可以构建 demo-success set 给老师展示，但不能进入主表。
- 正式目标应使用：

```text
Rel_task = CoreSubsetScore_task / FullDataScore_task * 100
Rel_avg = mean(Rel_task over five MITS tasks)
```

## 已实现内容

新增主逻辑模块：

```text
MITSv2/zhData/src/zhdata/selection/presel_traffic.py
```

新增 CLI 脚本：

```text
MITSv2/zhData/scripts/selection/build_presel_traffic_candidate_pool.py
MITSv2/zhData/scripts/selection/build_presel_traffic_reference_set.py
MITSv2/zhData/scripts/selection/write_uniform_presel_task_importance.py
MITSv2/zhData/scripts/selection/select_presel_traffic_core.py
MITSv2/zhData/scripts/selection/build_presel_traffic_mitsstyle_train.py
```

新增方法与运行说明：

```text
MITSv2/zhData/docs/method/2026-06-22_presel_traffic_mitsstyle_plan.md
```

## 当前流水线

```mermaid
flowchart TD
    A["MITS evidence QA + image index"] --> B["Build traffic candidate pool"]
    B --> C["Build 5% reference set"]
    C --> D["Reference model training on AutoDL"]
    D --> E["IRS task importance"]
    E --> F["Task weights"]
    B --> G["DINOv2 features + visual clusters"]
    F --> H["PreSel-style cluster budget"]
    G --> H
    H --> I["Core10/Core15 selected images"]
    I --> J["MITS-style caption + QA ShareGPT"]
    J --> K["3B QLoRA training"]
    K --> L["Hard/Easy/Clean + Public benchmark eval"]
```

## 本地 Smoke 结果

使用临时目录：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\tmp\presel_traffic_smoke
```

smoke 输入：

```text
QA:    evidence 前 5000 行
Index: evidence index 前 200 行
Scene: accident 子集
```

结果：

| 阶段 | 结果 |
|---|---:|
| Candidate images | 162 |
| Candidate QA | 5000 |
| Reference images, 5% | 8 |
| Core15 selected images | 24 |
| MITS-style ShareGPT samples | 24 |
| QA turns | 743 |
| Caption turns | 24 |
| Converted localization bbox answers | 18 |
| Missing image size count | 0 |

MITS-style smoke 任务分布：

| Task | Count |
|---|---:|
| background | 90 |
| counting | 149 |
| localization | 136 |
| reasoning | 83 |
| recognition | 285 |

说明：

- candidate/reference/core/mitsstyle 四步已能端到端跑通。
- 当前 core selection 已兼容现有 `features_*.npz` 和 `visual_clusters.npz`，不需要重新导出 JSONL feature。
- caption 会从原始 `json_path` 回读 `optimizedcaption` 或 `basecaption`；当前样例中主要回读到 `basecaption`。
- localization answer 会在导出 MITS-style 训练集时转为 Qwen2.5-VL 需要的绝对像素坐标，同时保留 normalized bbox 到记录字段中。

## 后续正式运行命令

### 1. 构建正式候选池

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

### 2. 构建 5% reference set

```powershell
python scripts\selection\build_presel_traffic_reference_set.py `
  --ratio 0.05
```

### 3. 临时写入 uniform task importance

真实 IRS 还没实现 loss 计算前，可以先用 uniform fallback 跑完整选择链路：

```powershell
python scripts\selection\write_uniform_presel_task_importance.py
```

正式论文实验不能只用 uniform fallback，需要后续补 AutoDL 上的 IRS loss 计算。

### 4. 选择 Core15 图像

```powershell
python scripts\selection\select_presel_traffic_core.py `
  --ratio 0.15 `
  --feature-input D:\Code\PyCode\MITS\MITSv2\zhData_outputs\features\dinov2 `
  --cluster-input D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\visual `
  --min-per-cluster
```

### 5. 构建 MITS-style 训练集

```powershell
python scripts\selection\build_presel_traffic_mitsstyle_train.py `
  --selected-images D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\images\selected_images_presel_traffic_core15.jsonl `
  --max-qa-per-image 64
```

需要上传到 AutoDL 的文件：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata-presel-traffic-core15-mitsstyle_sharegpt_autodl.json
```

AutoDL 目标路径：

```text
/root/autodl-tmp/data/zhdata_outputs/selection/qa/zhdata-presel-traffic-core15-mitsstyle_sharegpt_autodl.json
```

## AutoDL 训练命令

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

如果 48GB OOM，优先级：

```text
1. 降 MAX_LENGTH
2. 降 batch/accumulation 策略
3. 最后再把 MAX_PIXELS 从 2073600 降到 1048576
```

任何降配都需要记录到实验 summary，不能静默改变训练设定。

## 尚未完成

- 真正的 IRS loss 计算脚本还没有完成。
- 当前 `write_uniform_presel_task_importance.py` 只是为了让数据链路先跑通。
- Clean Eval 还没有构建。
- Public benchmark / VLMEvalKit 还没有接入。
- Full-data 3B 同配置分母还没有训练，因此现在不能严格计算 `Rel.(%)`。

## 风险边界

- 不能把根据模型预测结果筛出来的 success set 当正式评估集。
- demo-success set 可以用于老师展示和 qualitative visualization，但不能进入论文主表。
- 如果 Core15 达不到 full-data 97%，论文应转为：

```text
PreSel-Traffic 在 15% 数据下显著优于 random/visual-only baseline；
部分任务接近 full-data，但 localization 仍受小目标 grounding 和低分辨率限制。
```

## 明日优先级

1. 跑正式 candidate pool。
2. 跑正式 reference set。
3. 决定是否先用 uniform fallback 生成 Core15 训练集，还是先补 IRS loss。
4. 如果要严谨推进论文主线，优先补 IRS loss。
5. 构建 Core10/Core15 两个版本，先训练 3B Core15。
