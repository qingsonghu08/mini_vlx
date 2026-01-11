# 实施方案：移除COT并添加分类头 (方案B)

## 1. 架构概述

### 1.1 方案B: Classification Query 架构
使用可学习的 Query Token（类似 Driving Query），每个分类任务有独立的 Query。

```
[Prompt + Vision] + [Driving Query] + [Class Q1] + [Class Q2] + [Class Q3]
                                              ↓
                                           LLM
                                              ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                           Hidden States                                   │
├───────────────┬────────────────┬──────────┬──────────┬──────────────────┤
│ Prompt+Vision │ Driving Query  │ Class Q1 │ Class Q2 │ Class Q3         │
│    (ignore)   │      ↓         │    ↓     │    ↓     │    ↓             │
│               │  Waypoint Head │  Head 1  │  Head 2  │  Head 3          │
│               │      ↓         │    ↓     │    ↓     │    ↓             │
│               │   Waypoints    │ Logits 1 │ Logits 2 │ Logits 3         │
└───────────────┴────────────────┴──────────┴──────────┴──────────────────┘
```

### 1.2 方案优势
- ✅ 每个分类任务有专属 Query，可学习不同的"关注点"
- ✅ 与 Driving Query 架构风格一致
- ✅ 任务解耦，互不干扰

---

## 2. 修改的文件

| 文件 | 说明 |
|-----|------|
| `simlingo_training/models/driving.py` | 模型核心：添加 Query + 修改forward |
| `simlingo_training/utils/custom_types.py` | 数据类型：添加分类标签字段 |
| `simlingo_training/dataloader/dataset_driving.py` | 数据集：移除COT、添加标签占位符 |
| `simlingo_training/dataloader/datamodule.py` | Collate函数：批处理标签 |

---

## 3. driving.py 核心修改

### 3.1 `__init__` - 初始化 Query + Head

```python
# 可学习的 Classification Query Embeddings
self.class_query_1 = nn.Parameter(0.02 * torch.randn((1, 1, hidden_size)))
self.class_query_2 = nn.Parameter(0.02 * torch.randn((1, 1, hidden_size)))
self.class_query_3 = nn.Parameter(0.02 * torch.randn((1, 1, hidden_size)))

# 分类头
self.classifier_head_1 = nn.Linear(hidden_size, 10)
self.classifier_head_2 = nn.Linear(hidden_size, 10)
self.classifier_head_3 = nn.Linear(hidden_size, 10)
```

### 3.2 `forward` - 拼接 Query 并提取特征

```python
# 拼接所有输入
input_embed_concat = torch.cat((
    input_embed,          # Prompt + Vision
    driving_tokens,       # Driving Query
    class_q1, class_q2, class_q3  # Classification Queries
), dim=1)

# LLM forward
features, logits = self.language_model.forward(input_embed_concat)

# 从最后3个位置提取分类特征
class_feat_1 = features[:, -3, :]  # Class Q1 位置
class_feat_2 = features[:, -2, :]  # Class Q2 位置
class_feat_3 = features[:, -1, :]  # Class Q3 位置

# Driving features (在 Class Query 之前)
driving_features = features[:, -(len_driving + 3):-3, :]
```

---

## 4. 序列位置示意图

```
Position:    0    ...    N-1      N     N+D-1   N+D   N+D+1  N+D+2
Content: [Prompt+Vision] | [Driving Query] | [CQ1] [CQ2] [CQ3]
                         |        ↓        |   ↓     ↓     ↓
                         |   Waypoints     | Cls1  Cls2  Cls3
```

---

## 5. 后续待办

### 添加真实分类标签
在 `dataset_driving.py` 的 `__getitem__` 中修改:

```python
# 从数据文件加载
class_label_1 = current_measurement.get('class_label_1', 0)
class_label_2 = current_measurement.get('class_label_2', 0)
class_label_3 = current_measurement.get('class_label_3', 0)
```

---

## 6. 注意事项

> [!IMPORTANT]
> **Classification Query 是可学习参数** - 会在训练中更新

> [!TIP]
> **每个Query独立学习** - 可以关注场景的不同方面
