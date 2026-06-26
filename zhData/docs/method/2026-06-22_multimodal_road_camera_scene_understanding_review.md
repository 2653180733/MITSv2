# 多模态道路摄像头交通场景理解系统综述框架

本文档整理“多模态道路摄像头下的交通场景理解”的系统综述框架，服务于后续 zhData / MITS 论文的 Related Work、Problem Definition 和 Motivation 写作。

建议综述定位为：

```text
面向道路摄像头的多模态交通场景理解：
从传统视觉感知到 VLM/MLLM 驱动的识别、计数、定位、风险推理与多视角协同。
```

综述边界包括固定道路监控摄像头、高速/城市路侧摄像头、车载前视/多视角摄像头、V2X infrastructure-side camera，以及视频交通事故分析。但主线应强调 roadside / surveillance camera understanding，避免写成泛 autonomous driving 综述。

## 1. 综述研究问题

### RQ1：道路摄像头交通场景理解的任务体系是什么？

| 任务 | 典型问题 | 代表文献 |
|---|---|---|
| Object/Event Recognition | 是否有事故、施工、拥堵、烟火、行人、锥桶 | MITS, HazardNet |
| Counting | 车辆、行人、锥桶数量，拥堵密度 | GroundCount, MITS |
| Localization/Grounding | 输出目标 bbox、风险区域、事故位置 | Qwen2.5-VL, MLLM-SUL, LocateAnything |
| Scene Attribute / Background | 天气、路面湿滑、道路结构、光照 | Multi-Agent Highway Understanding, CAR-Scenes |
| Reasoning / Risk Analysis | 事故原因、风险方向、多摄像头证据融合 | SeeUnsafe, LTD/UniVLT, V2X-QA |

### RQ2：现有数据集是否真正覆盖道路摄像头场景？

| 数据类型 | 特点 | 代表文献 |
|---|---|---|
| Traffic surveillance datasets | 固定路侧摄像头，接近 MITS 研究主题 | MITS, LTD, Highway scene datasets |
| Autonomous driving datasets | 车载视角，多用于驾驶决策和规划 | DriveVLM, DriveLM/LMAD, MMDrive |
| V2X/cooperative datasets | 车端、路端、协同视角 | V2X-QA, RoboDriveVLM |

综述中应明确区分：

```text
Autonomous driving VLM ≠ traffic surveillance VLM
```

车载任务更关注 ego decision / planning，路侧监控更关注宏观交通状态、异常事件、跨摄像头风险理解和小目标 grounding。

### RQ3：主流模型路线有哪些？

| 范式 | 核心思路 | 优点 | 问题 |
|---|---|---|---|
| General VLM zero-shot / prompting | GPT-4o、Qwen2.5-VL、InternVL 直接推理 | 成本低，快速验证 | 计数、bbox、小目标不稳定 |
| Domain SFT | 用交通 QA 微调 VLM | 对领域任务有效 | 依赖数据质量和任务分布 |
| Expert-adapter / MoE | 按任务或视角训练专家 | 适合 V2X、多任务 | 工程复杂 |
| Detector-grounded VLM | 先检测，再给 VLM 结构化目标信息 | 改善 counting/localization | 依赖检测器 |
| RL/RFT grounding | 用 IoU 或答案正确性做强化学习 | 对 localization 有潜力 | 成本高，训练复杂 |

关键参考：

- Qwen2.5-VL：动态分辨率、bbox/point grounding 能力。
- Visual-RFT：IoU reward 可用于视觉定位强化。
- GroundCount：VLM 计数失败与空间 grounding 缺陷相关。
- SOUBench：MLLM 小目标理解仍然薄弱。
- LocateAnything：传统 bbox token-by-token 生成存在几何一致性问题。

## 2. 推荐章节结构

### 第 1 章：Introduction

写作重点：

```text
道路摄像头数量大、场景复杂、异常事件稀疏、人工监控成本高。
传统检测/分类方法只能输出结构化标签，难以支持开放式问答、因果解释、风险推理。
VLM/MLLM 为交通场景理解提供了新范式，但在小目标、计数、定位和多摄像头推理上仍存在明显短板。
```

### 第 2 章：Problem Definition and Task Taxonomy

输入形式：

```text
single image
short traffic video
multi-camera images
optional sensor metadata
natural language query
```

输出形式：

```text
class label
count
bbox / point
short answer
explanation
risk direction
structured report
```

任务层级图：

```mermaid
flowchart TD
    A["Road Camera Traffic Scene Understanding"] --> B["Perception"]
    A --> C["Grounding"]
    A --> D["Reasoning"]
    A --> E["Deployment"]

    B --> B1["Recognition"]
    B --> B2["Counting"]
    B --> B3["Scene Attributes"]

    C --> C1["Object Localization"]
    C --> C2["Risk Region Grounding"]
    C --> C3["Small Object Understanding"]

    D --> D1["Event Reasoning"]
    D --> D2["Accident Analysis"]
    D --> D3["Multi-Camera Reasoning"]

    E --> E1["Edge Inference"]
    E --> E2["Latency"]
    E --> E3["Reliability and Safety"]
```

### 第 3 章：Datasets and Benchmarks

建议表格字段：

```text
Dataset
Year
Camera Type
Modality
Tasks
Annotation Type
Scale
Open-source
Limitations
```

重点数据集与基准：

| Dataset / Benchmark | 年份 | 重点 |
|---|---:|---|
| MITS | 2025 | ITS 专用大规模图像+QA，五类任务 |
| HazardQA / HazardNet | 2025 | 交通安全事件 VQA，边缘小模型 |
| RoadscapesQA | 2026 | 道路场景 VQA，含 bbox |
| LTD / UniVLT | 2026 | 路侧摄像头，开放式安全推理 |
| V2X-QA | 2026 | ego / infrastructure / cooperative 视角 |
| NuScenes-SpatialQA | 2025 | 自动驾驶空间理解 |
| VLADBench | 2025 | AD 细粒度 VLM 评估 |
| SOUBench | 2026 | 小目标理解，含 driving 场景 |

### 第 4 章：Model Architectures

建议按以下技术线展开：

```text
CLIP/LLaVA-style VLM
→ Qwen2.5-VL / InternVL / GPT-4o general MLLM
→ traffic-domain SFT model
→ multi-agent / MoE / V2X-specialized model
→ detector-grounded or RL-enhanced model
```

需要突出两类能力：

```text
semantic reasoning ability
spatial grounding ability
```

可以用于引出本文 gap：

```text
现有道路交通 VLM 研究重模型微调，轻数据选择；
重整体分数，轻任务分布；
重 recognition/reasoning，弱 counting/localization。
```

### 第 5 章：Training and Data Selection

这一章直接服务 zhData/MITS 论文。

| 方向 | 代表方法 | 对本文的启发 |
|---|---|---|
| Full-data SFT | MITS full-data traffic model | 上界强，但成本高 |
| Subset selection | PreSel, ScalSelect | 核心子集有意义 |
| Task-aware selection | PreSel IRS task quota | 可引入 reference-model-driven quota |
| Grounding-focused training | Visual-RFT, Point-RFT | localization 不能只靠普通 SFT |
| Detector-assisted training/inference | GroundCount | counting 需要显式空间证据 |

### 第 6 章：Evaluation Protocols

| 评估对象 | 指标 |
|---|---|
| Recognition | accuracy / F1 |
| Counting | exact match / bin accuracy / MAE |
| Localization | IoU@0.5 / mean IoU / parse rate |
| Reasoning | GPT judge / human evaluation / structured rubric |

必须单独讨论：

```text
automatic scoring vs LLM judge
strict scoring vs relaxed scoring
easy eval vs hard eval
```

这与当前 zhData hard/easy eval 设计直接对应。

### 第 7 章：Open Challenges

1. 小目标理解弱：SOUBench 显示 MLLM 在小目标理解上仍不稳定。
2. 计数幻觉严重：GroundCount 指出空间 grounding 缺失会导致计数错误。
3. bbox 输出格式与真实定位能力混淆：Qwen2.5-VL、LocateAnything、Visual-RFT 都说明定位能力不能只看文本是否像 bbox。
4. 路侧摄像头与车载摄像头存在 domain gap。
5. 多摄像头证据融合仍不成熟：LTD、V2X-QA 是重要参考。
6. 评估协议不统一：open-ended QA、MCQA、bbox、risk report 混杂。
7. 低成本训练与实际部署约束：单卡 48GB、边缘部署、实时性。

### 第 8 章：Future Directions

建议未来方向：

```text
Task-aware data selection
Grounding-enhanced SFT/RFT
Detector-VLM hybrid counting
Multi-view traffic reasoning
Efficient edge VLM
Standardized hard/easy benchmark
Human-in-the-loop safety evaluation
```

## 3. 可直接用于论文的综述分类框架

```mermaid
flowchart LR
    A["Traffic Scene Understanding<br/>from Road Cameras"] --> B["Data"]
    A --> C["Tasks"]
    A --> D["Models"]
    A --> E["Training"]
    A --> F["Evaluation"]
    A --> G["Deployment"]

    B --> B1["Surveillance Images"]
    B --> B2["Traffic Videos"]
    B --> B3["Multi-Camera / V2X"]
    B --> B4["Synthetic / Generated QA"]

    C --> C1["Recognition"]
    C --> C2["Counting"]
    C --> C3["Localization"]
    C --> C4["Scene Attributes"]
    C --> C5["Risk Reasoning"]

    D --> D1["General MLLM"]
    D --> D2["Traffic-SFT MLLM"]
    D --> D3["MoE / Agent"]
    D --> D4["Detector-Grounded VLM"]

    E --> E1["Full-data SFT"]
    E --> E2["Subset Selection"]
    E --> E3["Format Calibration"]
    E --> E4["Visual RFT"]

    F --> F1["Accuracy"]
    F --> F2["Counting EM"]
    F --> F3["IoU"]
    F --> F4["LLM Judge"]
    F --> F5["Hard/Easy Split"]

    G --> G1["Edge Inference"]
    G --> G2["Latency"]
    G --> G3["Safety"]
    G --> G4["Privacy"]
```

## 4. 重点参考文献清单

| 方向 | 文献 |
|---|---|
| ITS 专用 VLM 数据集 | MITS |
| 路侧开放式交通推理 | LTD / UniVLT |
| V2X 多视角推理 | V2X-QA |
| 交通事故视频分析 | SeeUnsafe |
| 高速场景多智能体推理 | Multi-Agent Highway Understanding |
| 边缘交通安全 VLM | HazardNet |
| AD VLM 系统 | DriveVLM |
| AD 细粒度评估 | VLADBench |
| 空间推理 benchmark | NuScenes-SpatialQA |
| 多模态 3D 驾驶理解 | MMDrive |
| Qwen 基座能力 | Qwen2.5-VL |
| 计数幻觉 | GroundCount |
| 小目标理解 | SOUBench |
| bbox grounding | LocateAnything |
| 视觉强化微调 | Visual-RFT |
| 数据选择 | PreSel, ScalSelect |

## 5. 推荐论文切入点

不要写成普通“交通 VLM 应用”综述。建议把综述最后收束到：

```text
现有多模态交通场景理解研究已经证明 VLM/MLLM 在道路摄像头场景中有效，
但 full-data SFT 成本高，且任务分布不均会导致 counting 和 localization 失败。
现有数据选择方法多面向通用 VLM 数据集，缺少面向交通监控任务结构的 task-aware subset selection。
因此，面向 recognition/counting/localization 的任务感知核心子集筛选，是道路摄像头 MLLM 低成本适配中的关键问题。
```

这可以自然引出当前 zhData/MITS 方法：

```text
从大规模 MITS 中选择 15% 核心子集，
在低成本 3B/7B VLM 上逼近 full-data traffic model，
并通过 hard/easy eval 证明数据选择对不同难度交通任务的影响。
```

## 6. 后续补充要求

当前框架基于截至 2026-06-22 的 arXiv / GitHub / 项目参考文献整理。正式写论文前建议补充一轮数据库检索：

```text
IEEE Xplore
ScienceDirect
Springer
ACM Digital Library
Web of Science
```

检索式建议：

```text
("traffic scene understanding" OR "roadside camera" OR "traffic surveillance")
AND ("vision-language model" OR "multimodal large language model" OR "visual question answering")

("intelligent transportation" OR "road traffic")
AND ("visual grounding" OR "counting" OR "object localization")
AND ("multimodal" OR "VLM" OR "MLLM")
```

正式系统综述需要记录：

```text
检索数据库
检索时间
检索关键词
纳入/排除标准
去重流程
最终文献数量
```
