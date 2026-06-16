# 2026-06-16 Easy/Hard 分层评估与 zhData-v3 数据集构建总结

## 1. 今日目标

今天围绕 zhData 当前结果偏低的问题，完成了三件事：

1. 将原有 `eval-balanced-1750` 明确定义为 Hard Eval。
2. 新增并构建 Easy Eval，用于难度分层评估。
3. 基于 v2 与 Traffic Full 在 Easy/Hard 上的差异，构建 zhData-v3 校准式 refinement 数据集。

核心论文目标不变：在 48GB AutoDL 单卡成本约束下，构建一个可以支撑 SCI Q2 论文叙事的数据筛选方法，而不是单纯追求一次实验分数。

## 2. Easy/Hard 测试集

原有 `eval-balanced-1750` 实际上是 Hard Eval。构建逻辑在每个 `scene x task` 单元中优先选择高难度样本，导致：

| 指标 | Hard Eval |
|---|---:|
| 总 QA | 1750 |
| 唯一图像 | 1750 |
| Counting 分布 | `4+`: 350 |
| Localization 分布 | `small`: 350 |
| Localization 正框 | 350 |

新增 Easy Eval：

| 指标 | Easy Eval |
|---|---:|
| 总 QA | 1750 |
| 唯一图像 | 1750 |
| Counting 分布 | `0`: 350 |
| Localization 分布 | `large`: 283, `medium`: 67 |
| Localization 正框 | 350 |
| 与 Hard/v1/v2 训练图像重叠 | 0 |

输出文件：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-easy-1750.jsonl
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-easy-1750_autodl.jsonl
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-easy-1750_summary.json
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-easy-1750_summary.md
```

## 3. v2 与 Traffic Full 评估结果

所有结果均使用 strict/original 自动评分，不使用 relaxed。

| 模型 / 测试集 | Automated Avg | Recognition | Counting | Localization |
|---|---:|---:|---:|---:|
| zhData-v2 Hard | 52.33 | 60.29 | 79.39 | 17.31 |
| zhData-v2 Easy | 66.46 | 98.29 | 53.14 | 47.94 |
| Traffic Full Hard | 56.58 | 68.86 | 84.86 | 16.02 |
| Traffic Full Easy | 82.12 | 98.00 | 97.43 | 50.94 |

关键结论：

| 现象 | 解释 |
|---|---|
| Easy/Hard 分数差异明显 | 测试集难度分层有效 |
| v2 Easy Recognition 达到 98.29 | v2 基础识别能力已经较强 |
| v2 Easy Counting 只有 53.14 | v2 对 `count=0` 负样本严重误报 |
| Traffic Full Easy Counting 97.43 | Easy Counting 本身不是错误测试集，问题在 v2 训练分布 |
| v2 Easy Localization 47.94，Traffic Full 50.94 | v2 定位并非完全失败，但仍有场景和格式问题 |
| v2 Hard Localization 17.31 | 小目标 localization 仍是核心瓶颈 |

v2 Easy Counting 的主要错误结构：

| GT count | v2 Pred count | 数量 |
|---:|---:|---:|
| 0 | 0 | 186 |
| 0 | 1 | 119 |
| 0 | 2 | 43 |
| 0 | 3 | 1 |
| 0 | 5 | 1 |

Traffic Full 对照：

| GT count | Traffic Full Pred count | 数量 |
|---:|---:|---:|
| 0 | 0 | 341 |
| 0 | 1 | 8 |
| 0 | 10 | 1 |

因此，v3 的主要目标不能再是继续增加正样本，而必须引入负样本校准。

## 4. Localization 评分解释

Localization 不是要求预测框与标准框完全相等。当前评分使用 IoU：

```text
IoU(a, b) = area(a intersect b) / area(a union b)
score = sum(matched IoU) / number_of_gt_boxes
```

含义：

| 情况 | 分数 |
|---|---:|
| 预测框和 GT 框完全重合 | 1.0 |
| 部分重合 | 0 到 1 |
| 没有重合 | 0 |
| GT 有多个框但漏掉一部分 | 按 GT 数量平均扣分 |
| 输出文本而非 bbox | 解析不到框，0 分 |

Hard localization 低分的主要原因是：Hard Eval 的 localization 全部是 small bbox。小框对坐标偏移极其敏感，轻微偏差也会让 IoU 大幅下降。

## 5. zhData-v3 数据集构建

v3 正式命名：

```text
zhdata15-auto3-calibrated-refine
```

新增代码：

```text
D:\Code\PyCode\MITS\MITSv2\zhData\src\zhdata\selection\auto3_calibrated_refine.py
D:\Code\PyCode\MITS\MITSv2\zhData\scripts\selection\build_auto3_calibrated_refine_set.py
```

重要修正：

原计划从 `selected_image_qa_pool.jsonl` 构建 v3，但该文件本身来自 v1/v2 的 `selected_images_15pct.jsonl`。如果同时排除 v1/v2 训练图像，候选池会被全部排空。因此 v3 改为从全量 evidence QA 构建：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\evidence\mits_evidence_qa.jsonl
```

并排除：

```text
eval-balanced-1750.jsonl
eval-balanced-easy-1750.jsonl
selected_images_15pct.jsonl
zhdata15-auto3-refine.jsonl
```

这意味着 v3 与 Hard Eval、Easy Eval、v1 训练图像、v2 refinement 图像均无重叠，实验更干净。

## 6. v3 数据集结果

输出文件：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata15-auto3-calibrated-refine.jsonl
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata15-auto3-calibrated-refine_sharegpt_autodl.json
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\summaries\zhdata15-auto3-calibrated-refine_summary.json
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\summaries\zhdata15-auto3-calibrated-refine_summary.md
```

整体统计：

| 指标 | 结果 |
|---|---:|
| selected QA | 64,000 |
| ShareGPT 图像样本 | 26,359 |
| 平均 QA / 图 | 2.43 |
| 最大 QA / 图 | 8 |
| 最大同任务 QA / 图 | 4 |
| 预计 optimizer steps | 1,648 |
| eval / v1 / v2 图像重叠 | 0 |
| AutoDL 图片路径错误 | 0 |

任务分布：

| 任务 | 数量 |
|---|---:|
| localization | 25,600 |
| counting | 22,400 |
| recognition | 16,000 |

Counting 校准分布：

| count_bin | 数量 | 比例 |
|---|---:|---:|
| 0 | 8,960 | 40% |
| 1 | 4,480 | 20% |
| 2-3 | 4,480 | 20% |
| 4+ | 4,480 | 20% |

Localization 分布：

| 指标 | 数量 / 比例 |
|---|---:|
| positive bbox | 25,600 / 100% |
| no-object | 0 / 0% |
| accident + jam | 12,784 / 49.94% |
| small bbox | 11,570 |
| medium bbox | 10,527 |
| large bbox | 3,503 |
| multi bbox | 16,209 |

Recognition 分布：

| bucket | 数量 |
|---|---:|
| yes/no positive | 4,800 |
| yes/no negative | 4,000 |
| vehicle/type/list | 4,000 |
| scene/event | 3,200 |

## 7. 当前判断

v3 数据集已经满足核心校准目标：

| 目标 | 是否满足 |
|---|---|
| 修复 `count=0` 负样本不足 | 是 |
| 保留 hard counting | 是 |
| 强化 accident/jam localization | 是 |
| 保持 recognition 正负样本 | 是 |
| 排除 hard/easy eval | 是 |
| 排除 v1/v2 训练图像 | 是 |

需要注意的代价：

| 问题 | 说明 |
|---|---|
| 图像样本数较多 | 26,359，比 v2 的 9,972 多 |
| 完整 1 epoch 成本较高 | 约 1,648 optimizer steps |
| 不建议直接跑满 | 建议先 smoke，再 600 steps |

## 8. 下一步建议

上传到 AutoDL 的文件：

```text
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\selection\qa\zhdata15-auto3-calibrated-refine_sharegpt_autodl.json
```

AutoDL 目标路径：

```text
/root/autodl-tmp/data/zhdata_outputs/selection/qa/zhdata15-auto3-calibrated-refine_sharegpt_autodl.json
```

建议训练策略：

1. 先跑 20 step smoke，确认路径、显存、数据格式无误。
2. 正式训练先跑 600 steps，不跑满 1 epoch。
3. 训练后先评 Easy Eval，再评 Hard Eval。
4. 成功标准：
   - Easy Counting 明显高于 v2 的 53.14，目标至少 80+。
   - Easy Recognition 不低于 95。
   - Easy Localization 不低于 47.94。
   - Hard Counting 尽量不低于 79.39。
   - Hard Localization 不低于 17.31。

论文叙事上，v1/v2 可以作为 pilot/ablation，说明只强化正样本和困难样本会导致负样本校准不足；v3 作为正式方法，提出 Auto3-Calibrated Selection，同时考虑正样本 grounding、负样本校准、任务均衡和场景难度。

## 9. 关于 v3 与 v1/v2 的重叠关系

当前构建出的 v3 数据集与以下集合的图像重叠均为 0：

| 排除对象 | 是否排除 | 目的 |
|---|---|---|
| Hard Eval: `eval-balanced-1750` | 是 | 防止测试集泄漏 |
| Easy Eval: `eval-balanced-easy-1750` | 是 | 防止难度分层测试集泄漏 |
| v1 15% 图像集: `selected_images_15pct.jsonl` | 是 | 保证 v3 是独立 refinement 数据 |
| v2 auto3-refine: `zhdata15-auto3-refine.jsonl` | 是 | 避免 v2 与 v3 图像重复 |

这意味着 v3 不是在 v1/v2 原图像上继续挑 QA，而是从完整 evidence QA 池中重新选择一批 eval-clean、train-clean 的图像与 QA。这样做的优点是实验更严谨，能够把 v3 写成一个独立的 calibrated refinement 数据选择阶段；缺点是图像样本数变多，训练成本高于 v2。

如果后续训练成本不可接受，可以构建一个 `v3-lite` 版本：只排除 Hard/Easy Eval，允许与 v1/v2 训练图像重叠。这个版本训练更便宜，但论文中必须明确说明它是基于已有训练图像的二阶段 QA 重采样，而不是完全独立的新图像选择。

## 10. 今日形成的论文叙事

今天的结果可以形成一个比较清晰的论文逻辑：

1. 原始 Hard Eval 暴露出交通 VLM 在小目标定位、复杂计数和高难场景上的瓶颈。
2. Easy Eval 证明部分任务并非评估算法错误，而是存在明确的难度分层。
3. v2 在 Easy Recognition 上表现很好，但在 `count=0` 和 localization 上仍有缺陷，说明仅靠“高证据、高难度、正样本强化”不足。
4. Traffic Full 作为上界参考，证明 Easy Counting 可以达到较高水平，因此 v2 的低分主要来自训练分布和校准不足。
5. v3 因此引入 Auto3-Calibrated Selection，将 recognition/counting/localization 的失败模式显式写入选择规则，作为正式方法版本。

后续实验应围绕 v3 是否能提升 Easy Counting、稳定 Easy Recognition、改善 Easy/Hard Localization 展开。若 v3 有效，v1/v2 可以作为消融实验支撑方法迭代；若 v3 仍不理想，则下一步应考虑训练策略层面的改动，例如更强 bbox 格式约束、单任务 localization adapter 或引入 grounding 专用损失，而不是继续只改数据分布。
