# VLA 3-Head Classification Labeler

## 概述

`vla_2head_classification.py` 是一个分类标注工具，从CARLA驾驶数据中提取**3个head**的分类标签：
1. **Action Route** (路线动作，8类)
2. **Action Speed** (速度动作，7类)
3. **Reason Speed** (速度原因，10类)

**核心特性**：
- ✅ 继承自 `COMsGenerator`，确保100%逻辑一致性
- ✅ 所有分类规则直接来自 `carla_commentary_generator.py`
- ✅ 输出独立分类，可直接用于模型训练
- ✅ 无需重新实现逻辑，降低维护成本

---

## 为什么是"3-Head"？

本脚本标注了commentary的3个核心维度：
- **Head 1**: Action Route (从commentary的第一句话提取，8类)
- **Head 2**: Action Speed (从commentary的速度动作词提取，7类)
- **Head 3**: Reason Speed (从reason_speed逻辑提取，10类)

如果需要完整的5-Head标注（包括object, distance），需要进一步扩展此脚本。

---

## 分类标签

### Action Route (8 Classes)

| Class | Label | Commentary示例 | 触发条件 |
|-------|-------|---------------|---------|
| 0 | Follow | "Follow the route." | 默认动作 |
| 1 | Exit | "Exit the parking lot." | ParkingExit场景 |
| 2 | PrepareLaneChange | "Prepare to do a lane change." | 换道距离 < 20m |
| 3 | DoLaneChange | "Do a lane change." | 换道距离 < 10m |
| 4 | TurnLeft | "Turn left." | 左转距离 < 20m |
| 5 | TurnRight | "Turn right." | 右转距离 < 20m |
| 6 | Shift | Shift right "to make space..." | InvadingTurn场景 |
| 7 | Return | Go back to original route | 返回原路线 |

### Action Speed (7 Classes)

| Class | Label | Commentary示例 | 关键区别 |
|-------|-------|---------------|---------|
| 0 | RemainStopped | "Remain stopped." | **已经停止** (current_speed < 0.2) |
| 1 | Stop | "Stop." | **需要停止** (avg_future_speed < 0.2) |
| 2 | MaintainSpeed | "Maintain speed." | 保持正常速度 (>71% limit) |
| 3 | MaintainReducedSpeed | "Maintain the reduced speed." | 保持降低速度 (≤71% limit) |
| 4 | Accelerate | "Accelerate." | 加速 |
| 5 | Decelerate | "Decelerate." | 减速 |
| 6 | WaitGap | "Wait for a gap..." | 换道等待间隙 |

### Reason Speed (10 Classes)

| Class | Label | 语义 | 触发条件 | 代码行 |
|-------|-------|------|---------|--------|
| 0 | ClearedStopSign | 刚通过停止标志 | stop_sign + 距离<5m + 正在加速 | 750-760 |
| 1 | PreventCollision | 避免碰撞 | vehicle_hazard=True | 762-781 |
| 2 | AvoidCrossingWalker | 避让横穿行人 | walker_hazard=True | 783-793 |
| 3 | StayBehindVehicle | 跟随车辆 | speed_reduced_by vehicle类型 | 807-834 |
| 4 | StayBehindNonVehicle | 受交通控制影响 | speed_reduced_by 交通灯/标志 | 836-854 |
| 5 | GreenLight | 绿灯通行 | traffic_light=Green | 857-865 |
| 6 | DriveThroughJunction | 驶过路口 | is_in_junction + 不减速 | 868-870 |
| 7 | ReachTargetSpeed | 达到目标速度 | 无障碍物 + 非维持状态 | 873-875 |
| 8 | MaintainCurrentSpeed | 保持当前速度 | maintain=True | 873 |
| 9 | NoSpecificReason | 无特殊原因 | 默认/其他情况 | 默认 |

---

## 使用方法

### 环境准备
```bash
module load conda
conda activate simlingo
```

### 快速测试（100样本）
```bash
python vla_2head_classification.py \
  --data_directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output_directory ./datasets/classification_output_3head \
  --random_subset_count 100
```

### 生产运行（全数据集）
```bash
python vla_2head_classification.py \
  --data_directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output_directory ./datasets/classification_3head \
  --skip_existing --num_workers 16
```

### 均匀采样（每10帧采1帧）
```bash
python vla_2head_classification.py \
  --data_directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output_directory ./classification_output \
  --sample_frame_mode uniform \
  --sample_uniform_interval 10

### 生产运行（全数据集）
```bash
python vla_2head_classification.py \
  --data-directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output-directory /datashare/hin4sgh/simlingo_vlx/classification \
  --skip_existing
```

### 均匀采样（每10帧采1帧）
```bash
python vla_2head_classification.py \
  --data-directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output-directory ./classification_output \
  --sample_frame_mode uniform \
  --sample_uniform_interval 10
```

---

## 输出格式

每帧生成一个 `classification/*.json.gz` 文件：

```json
{
    "image": "/data/.../rgb/0123.jpg",
    "scenario_name": "ParkingExit",
    "frame_number": 123,
    "action_route": {
        "class_id": 1,
        "class_name": "Exit"
    },
    "action_speed": {
        "class_id": 5,
        "class_name": "Decelerate"
    },
    "reason_speed": {
        "class_id": 3,
        "class_name": "StayBehindVehicle"
    }
}
```

**注意**: 如果训练时需要one-hot编码，可以根据`class_id`自行转换。

---

## 统计信息

运行完成后会生成 `classification_stats.json`：

```bash
cat classification_output/classification_stats.json
```

示例输出:
```json
{
    "total_samples": 10000,
    "action_route": {
        "distribution": {
            "Follow": 7845,
            "Exit": 123,
            "PrepareLaneChange": 456,
            ...
        },
        "percentages": {
            "Follow": "78.45%",
            ...
        }
    },
    "action_speed": {
        "distribution": {
            "RemainStopped": 1234,
            "Stop": 456,
            ...
        },
        "percentages": {...}
    },
    "reason_speed": {
        "distribution": {
            "StayBehindVehicle": 3456,
            "NoSpecificReason": 2345,
            ...
        },
        "percentages": {...}
    }
}
            "Follow": "78.45%",
            ...
        }
    },
    "action_speed": {
        "distribution": {
            "RemainStopped": 1234,
            "Stop": 456,
            ...
        },
        "percentages": {...}
    }
}
```

---

## 命令行参数

### 必需参数
| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `--data_directory` | `/data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10` | 输入数据路径 |
| `--output_directory` | `/datashare/hin4sgh/simlingo_vlx/classification` | 输出路径 |

### 采样参数
| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `--random_subset_count` | `0` | 随机采样数量（0=全部） |
| `--sample_frame_mode` | `all` | 采样模式：`all`/`uniform`/`keyframes` |
| `--sample_uniform_interval` | `10` | 均匀采样间隔 |

### 其他参数
| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `--skip_existing` | `True` | 跳过已处理的文件 |
| `--save_examples` | `False` | 保存可视化示例 |
| `--filter_routes_by_result` | `False` | 仅处理完美驾驶路线 |

---

## 关键实现细节

### 1. 继承设计
```python
class VLA2HeadClassificationLabeler(COMsGenerator):
    def create_commentary(self, path_id):
        # 使用父类的数据加载逻辑
        ...
        labels = self.extract_classification_labels(...)
        # 保存分类标签
```

### 2. 精确逻辑复制
```python
def extract_classification_labels(self, ...):
    # 完全按照carla_commentary_generator.py的逻辑
    # Lines 567-949: action_route
    # Lines 675-709: action_speed
    # 确保100%一致性
```

### 3. RemainStopped vs Stop的区别
```python
# Line 675: RemainStopped - 已经停止
if current_speed < 0.2 and abs(current_speed - avg_future) < 0.5:
    action_speed = 0  # RemainStopped

# Line 683: Stop - 需要停止
elif abs(current_speed - avg_future) < 0.5:
    if avg_future_target_speeds < 0.2:
        action_speed = 1  # Stop
```

---

## 常见问题

### Q1: 为什么叫3-Head而不是5-Head？
**A**: 本脚本标注了action_route、action_speed、reason_speed三个维度。完整的5-Head还需要object和distance。

### Q2: Reason Speed有什么用？
**A**: Reason Speed解释了"为什么采取某个速度动作"，例如：
- **ClearedStopSign**: 刚通过停止标志，正在加速
- **StayBehindVehicle**: 跟随前车
- **GreenLight**: 绿灯通行

这对可解释性AI和决策理解非常重要。

### Q3: Reason Speed的优先级是什么？
**A**: 按照代码逻辑（Lines 750-880）：
1. ClearedStopSign (最高优先级)
2. PreventCollision
3. AvoidCrossingWalker
4. StayBehindVehicle / StayBehindNonVehicle
5. GreenLight / DriveThroughJunction / ReachTargetSpeed / MaintainCurrentSpeed
9. NoSpecificReason (默认)

**注意**: 原始代码中的 `JunctionAwareness` 实际上是附加说明文字而非独立分类，已从10类系统中移除。

### Q4: RemainStopped和Stop有什么区别？
**A**: 
- **RemainStopped**: 车辆**已经停止**（current_speed < 0.2）并将保持停止
- **Stop**: 车辆**正在移动**但需要**立即停止**（avg_future_speed < 0.2）

### Q5: 分类标签是否与commentary文本一致？
**A**: 是的！详见 `COMMENTARY_TO_LABEL_MAPPING.md`，每个标签都对应commentary中的确切逻辑。

---

## 性能优化

### 并行处理（推荐）
```bash
# 将数据分成4份并行处理
python vla_2head_classification.py \
  --data_directory /path/to/data \
  --output_directory ./output_part1 \
  --random_subset_count 25000 &

python vla_2head_classification.py \
  --data_directory /path/to/data \
  --output_directory ./output_part2 \
  --random_subset_count 25000 &
```

### 断点续传
```bash
# 使用 --skip_existing 自动跳过已处理文件
python vla_2head_classification.py \
  --data_directory /path/to/data \
  --output_directory ./output \
  --skip_existing
```

---

## 与原始Commentary的关系

```
Commentary生成流程:
carla_commentary_generator.py
    ↓
生成完整commentary文本
    ↓ (分解)
    ├─ action_route (第1句话) → 分类为8类
    └─ action_speed (速度动作) → 分类为7类

本脚本复用同样的逻辑，直接提取分类标签！
```

---

## 相关文档

- **`readme.md`** - 主README，包含所有工具的使用说明
- **`COMMENTARY_TO_LABEL_MAPPING.md`** - Commentary与标签的精确映射对照表
- **`VLA_3HEAD_ALTERNATIVE_DESIGN.md`** - VLA架构设计理念

---

## 示例工作流

```bash
# 1. 测试运行
python vla_2head_classification.py \
  --random_subset_count 100 \
  --output_directory ./test_output

# 2. 检查输出
ls ./test_output/classification/
cat ./test_output/classification_stats.json

# 3. 验证几个样本
zcat ./test_output/classification/.../0123.json.gz | jq .

# 4. 全量运行
python vla_2head_classification.py \
  --output_directory /datashare/.../classification \
  --skip_existing
```

---

## License

与SimLingo项目保持一致。
