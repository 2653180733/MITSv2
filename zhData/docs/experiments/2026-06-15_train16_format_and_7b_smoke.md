# 2026-06-15 zhData Train16 训练格式修正与 7B Smoke 总结

## 背景

当前 zhData 的核心目标是服务于 MITS 交通多模态数据筛选论文，重点是证明：在有限 AutoDL 48GB 单卡预算下，通过图像级筛选和 QA 级监督预算控制，可以降低训练成本，并尽量接近更大规模训练的效果。

之前的训练格式存在明显问题：

- `zhdata15-qascore-300k_sharegpt_autodl.json` 使用的是 `1 QA = 1 个训练样本`。
- 300,000 条 QA 会变成大约 `300000 / 16 = 18,750` 个 optimizer steps。
- 这会导致训练时间过长，偏离最初目标：筛选核心优质数据，降低训练成本。

因此本次修正将主训练格式改为图像级多轮 ShareGPT：

- `1 张图像 = 1 个多轮训练样本`。
- 每张图像保留有限数量的高分 QA。
- 当前主版本使用 `train16`，即每张图最多保留 16 条 QA。

这样 zhData 的论文叙事会更清晰：

```text
15% 图像筛选 + 每图有限 QA 预算 + QAScore 排序
```

## 已完成的代码修改

修改文件：

- `D:\Code\PyCode\MITS\MITSv2\zhData\src\zhdata\train\grouped_sharegpt.py`
- `D:\Code\PyCode\MITS\MITSv2\zhData\scripts\train\run_zhdata_qlora_swanlab.sh`

主要修改：

- 新增训练格式变体：
  - `train8`
  - `train16`
  - `train24`
- 默认训练格式设为 `train16`。
- 默认图像级 ShareGPT 输出文件改为：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata15-qascore-train16_sharegpt_autodl.json
```

- 导出的图片路径使用 AutoDL 路径：

```text
/root/autodl-tmp/data/dataset/images
```

- 同一张图像内的 QA 排序规则：

```text
recognition -> counting -> localization -> reasoning -> background
```

- 同一任务内部按 `qa_score` 从高到低排序。
- 新增文本长度保护：

```text
max_conversation_chars = 12000
```

这个限制不会降低图像分辨率，只是避免少数超长多轮文本样本把训练推到 `max_length=4096` 边界，导致训练速度和显存不稳定。

- ShareGPT 的 `meta` 中保留复现实验所需字段：
  - `qa_ids`
  - `qa_scores`
  - `task_counts`
  - `mean_qa_score`
  - `image_score`

## Train16 数据集统计

生成文件：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata15-qascore-train16_sharegpt_autodl.json
```

统计文件：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\summaries\zhdata15-qascore-train16_summary.json
```

关键统计：

| 指标 | 数值 |
|---|---:|
| 源图像数 | 24,312 |
| 图像级训练样本数 | 24,312 |
| QA 总轮数 | 300,000 |
| 每图最大 QA 数 | 16 |
| 每图平均 QA 数 | 12.34 |
| 每图 QA 数 P50 | 16 |
| 每图 QA 数 P90 | 16 |
| 每图 QA 数 P95 | 16 |
| 估计 optimizer steps | 1,520 |
| 空样本丢弃数 | 0 |
| 因文本长度预算跳过数 | 0 |

任务分布：

| 任务 | QA 数量 |
|---|---:|
| recognition | 63,000 |
| counting | 66,000 |
| localization | 66,000 |
| reasoning | 75,000 |
| background | 30,000 |

场景图像分布：

| 场景 | 图像数量 |
|---|---:|
| accident | 4,845 |
| construction | 3,320 |
| firesmoke | 2,557 |
| jam | 1,167 |
| person_vehicle | 7,202 |
| spill | 3,080 |
| weather | 2,141 |

这个结果说明：当前训练成本已经从“按 QA 数量计算”改为“按筛选后的图像数量计算”，符合 zhData 的设计目标。

## Smoke 训练结果

已分析的 smoke 日志：

- `20260615_232515_train_zhdata15_qascore_train16_3b_qlora_smoke.log`
- `20260615_233100_train_zhdata15_qascore_train16_7b_qlora_smoke.log`

两次 smoke 均使用：

```text
/root/autodl-tmp/data/zhdata_outputs/selection/qa/zhdata15-qascore-train16_sharegpt_autodl.json
```

Swift 确认训练集行数：

```text
train_dataset num_rows: 24312
```

这证明新的图像级 `train16` 格式已经真正生效。

### 3B Smoke

模型路径：

```text
/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct
```

结果：

| 指标 | 数值 |
|---|---:|
| Exit code | 0 |
| Max steps | 20 |
| Runtime | 284 s |
| Train speed | 14.09 s/it |
| Memory | 46.05 GiB |
| Train loss | 0.6658 |
| 最后一条 loss | 0.5969 |
| 最后一条 token_acc | 0.8104 |

loss 从 `0.8927` 降到 `0.5969`，token accuracy 从 `0.7457` 升到 `0.8104`。

### 7B Smoke

模型路径：

```text
/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct
```

结果：

| 指标 | 数值 |
|---|---:|
| Exit code | 0 |
| Max steps | 10 |
| Runtime | 206.1 s |
| Train speed | 20.36 s/it |
| Memory | 45.52 GiB |
| Train loss | 0.7662 |
| 最后一条 loss | 0.6957 |
| 最后一条 token_acc | 0.7854 |

loss 从 `1.03` 降到 `0.6957`，token accuracy 从 `0.7374` 升到 `0.7854`。

未发现以下问题：

- `image not found`
- Windows 路径泄漏
- CUDA OOM
- 训练中断

## 训练时间估计

`train16` 完整一轮训练约为：

```text
24312 / 16 = 1520 optimizer steps
```

根据 smoke 速度估计：

| 模型 | Smoke 速度 | 预计完整训练时间 |
|---|---:|---:|
| 3B | 14.09 s/it | 约 6-7 小时 |
| 7B | 20.36 s/it | 约 9-10 小时 |

7B 的训练时间已经回到可接受范围，明显优于单 QA 300k 格式的 50 小时以上预估，也更接近之前旧 20% train32 实验的训练成本。

## 当前决策

用户决定跳过 3B proxy 主训练，直接运行 7B 主训练。

推荐命令：

```bash
cd /root/autodl-tmp/MITS

MODEL_SIZE=7b \
TRAIN_VARIANT=train16 \
NUM_TRAIN_EPOCHS=1 \
SAVE_STEPS=200 \
SAVE_TOTAL_LIMIT=3 \
bash MITSv2/zhData/scripts/train/run_zhdata_qlora_swanlab.sh
```

预期输出目录：

```text
/root/autodl-tmp/data/zhdata_train/zhdata15_qascore_train16_7b_qlora
```

预期日志目录：

```text
/root/autodl-tmp/data/zhdata_outputs/train/logs
```

## 对论文叙事的意义

这次修改对论文非常关键：

- 方法不再只是筛选 QA，而是图像级筛选和 QA 级预算控制结合。
- 训练成本由图像数量控制，更符合“减少视觉数据训练成本”的主张。
- QAScore 仍然有价值，因为它决定每张图像内部保留哪些高价值监督。
- `train16` 是当前 48GB 单卡约束下较稳妥的主实验格式：
  - 保留多任务监督；
  - 避免 optimizer steps 过多；
  - 不降低图像分辨率；
  - 显存接近上限但 smoke 已验证可跑。

当前论文主张可以表述为：

```text
zhData 通过选择紧凑的高价值图像子集，并为每张图像分配有限的高价值 QA 监督预算，在保持任务与场景覆盖的同时降低多模态微调成本。
```

## 后续步骤

1. 运行 7B `train16` 主训练。
2. 训练完成后收集：
   - `logging.jsonl`
   - SwanLab 曲线
   - checkpoint 路径
   - 总训练时间
   - 峰值显存
3. 在固定测试集上做推理评估。
4. 与已有基线比较：
   - old random20 baseline
   - old targeted / TEG baseline
   - 如果预算允许，再补 zhData 3B 或 train8/train24 消融
5. 论文结果表建议围绕以下维度组织：
   - 任务得分或准确率；
   - 训练时间；
   - 图像筛选比例；
   - QA 预算；
   - 成本-效果权衡。

## 文档写作约定

从本记录开始，zhData 相关实验日志、方法说明、训练记录和论文草稿默认使用中文撰写。只有代码变量名、命令、路径、日志原文和论文英文标题等必要内容保留英文。
