# 2026-06-16 zhData 评估流程说明

## 目标

7B `train16` 主训练已经完成，下一步需要在固定测试集 `eval-balanced-1750` 上评估模型效果。评估流程分为三步：

1. 将本地固定测试集转换为 AutoDL 图片路径版本。
2. 在 AutoDL 上加载 base model + LoRA adapter 做推理。
3. 对预测结果进行自动评分，并导出 background/reasoning 的待评审文件。

## 新增代码

- `src/zhdata/eval/sharegpt_eval.py`
- `src/zhdata/eval/predict_qwen25vl.py`
- `src/zhdata/eval/metrics.py`
- `scripts/eval/export_eval_for_autodl.py`
- `scripts/eval/predict_qwen25vl_eval.py`
- `scripts/eval/score_zhdata_eval.py`
- `scripts/eval/run_zhdata_eval.sh`

## 本地生成 AutoDL Eval 文件

在本地运行：

```powershell
cd D:\Code\PyCode\MITS\MITSv2\zhData

python scripts\eval\export_eval_for_autodl.py `
  --input D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-1750.jsonl `
  --output D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-1750_autodl.jsonl `
  --summary-json D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-1750_autodl_summary.json `
  --autodl-image-root /root/autodl-tmp/data/dataset/images
```

然后把下面文件上传到 AutoDL：

```text
本地：
D:\Code\PyCode\MITS\MITSv2\zhData_outputs\eval\eval-balanced-1750_autodl.jsonl

服务器：
/root/autodl-tmp/data/zhdata_outputs/eval/eval-balanced-1750_autodl.jsonl
```

## AutoDL Smoke 推理

先跑 20 条，确认 checkpoint、图片路径和推理链路正常：

```bash
cd /root/autodl-tmp/MITS

EVAL_LIMIT=20 \
MODEL_PATH=/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct \
ADAPTER_PATH=/root/autodl-tmp/data/zhdata_train/zhdata15_qascore_train16_7b_qlora/v0-20260615-233838/checkpoint-1520 \
bash MITSv2/zhData/scripts/eval/run_zhdata_eval.sh
```

Smoke 成功后应看到：

```text
Prediction output: /root/autodl-tmp/data/zhdata_outputs/eval/predictions/...
Score summary: /root/autodl-tmp/data/zhdata_outputs/eval/scores/.../summary.md
Exit code: 0
```

## AutoDL 全量推理

Smoke 没问题后跑完整 1750 条：

```bash
cd /root/autodl-tmp/MITS

MODEL_PATH=/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct \
ADAPTER_PATH=/root/autodl-tmp/data/zhdata_train/zhdata15_qascore_train16_7b_qlora/v0-20260615-233838/checkpoint-1520 \
bash MITSv2/zhData/scripts/eval/run_zhdata_eval.sh
```

## 输出文件

预测结果：

```text
/root/autodl-tmp/data/zhdata_outputs/eval/predictions/zhdata15_qascore_train16_7b_eval-balanced-1750.jsonl
```

自动评分结果：

```text
/root/autodl-tmp/data/zhdata_outputs/eval/scores/zhdata15_qascore_train16_7b/summary.json
/root/autodl-tmp/data/zhdata_outputs/eval/scores/zhdata15_qascore_train16_7b/summary.md
/root/autodl-tmp/data/zhdata_outputs/eval/scores/zhdata15_qascore_train16_7b/per_sample_scores.jsonl
```

需要人工或大模型评审的开放题：

```text
/root/autodl-tmp/data/zhdata_outputs/eval/scores/zhdata15_qascore_train16_7b/judge_background_reasoning.jsonl
```

## 评分说明

当前自动评分覆盖：

- `recognition`
- `counting`
- `localization`

其中：

- recognition 主要按 yes/no 或精确文本匹配。
- counting 提取数字后按计数误差给分。
- localization 解析 bbox 后按 IoU 给分。

`background` 和 `reasoning` 默认不自动评分，会输出到 `judge_background_reasoning.jsonl`。这些任务需要后续用人工或大模型裁判评分，否则 `full_avg` 会显示为 incomplete。

论文结果表初期可以先报告：

```text
automated_avg = recognition / counting / localization 的平均自动分
```

等开放题评审完成后，再报告完整的 MITS Avg。
