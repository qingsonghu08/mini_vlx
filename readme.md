# SimLingo Commentary Generation and VLA Classification

## Environment Setup
```bash
module load conda
conda activate simlingo
```

## 1. Commentary Generation (Original)

Generate natural language driving commentary from CARLA data.

### Quick Test (100 samples)
```bash
python carla_commentary_generator_main.py \
  --data-directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output-directory ./data_commentary \
  --save-examples \
  --output-examples-directory ./data_commentary \
  --random-subset-count 100
```

### Full Dataset
```bash
python carla_commentary_generator_main.py \
  --data-directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output-directory /datashare/hin4sgh/simlingo_vlx/data_commentary \
  --save-examples \
  --output-examples-directory /datashare/hin4sgh/simlingo_vlx/data_commentary
```

## 2. VLA 2-Head Classification Labeling ⭐

生成VLA 2-Head架构的分类标签，**100%逻辑一致性**保证。

**详细文档**: 📘 **`README_VLA_2HEAD_CLASSIFICATION.md`**

### 2个Head的分类输出

#### Action Route (8 classes)
| Class | Label | Commentary Text (from code) |
|-------|-------|----------------------------|
| 0 | Follow | "Follow the route." |
| 1 | Exit | "Exit the parking lot." |
| 2 | PrepareLaneChange | "Prepare to do a lane change." |
| 3 | DoLaneChange | "Do a lane change." |
| 4 | TurnLeft | "Turn left." |
| 5 | TurnRight | "Turn right." |
| 6 | Shift | templates['shift_right'] + " to make space for the traffic..." |
| 7 | Return | templates['go_back'] (return to original route) |

#### Action Speed (7 classes)
| Class | Label | Commentary Text (from code) |
|-------|-------|----------------------------|
| 0 | RemainStopped | templates['remain_stopped'] - "Remain stopped." |
| 1 | Stop | templates['stop_now'] - "Stop." |
| 2 | MaintainSpeed | templates['maintain_speed'] - "Maintain speed." |
| 3 | MaintainReducedSpeed | templates['maintain_reduced_speed'] - "Maintain the reduced speed." |
| 4 | Accelerate | templates['accelerate'] - "Accelerate." |
| 5 | Decelerate | templates['decelerate'] - "Decelerate." |
| 6 | WaitGap | templates['wait_gap'] - "Wait for a gap..." |

### Quick Test (100 samples)
```bash
python vla_2head_classification.py \
  --data_directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output_directory ./datasets/classification_output \
  --random_subset_count 100
```

### Full Dataset
```bash
python vla_2head_classification.py \
  --data_directory /data/datasets/driving/simlingo_data/simlingo_v2_2025_01_10 \
  --output_directory ./datasets/classification_output \
  --skip_existing
```

### Output Format
Each frame generates a `classification/*.json.gz` file:
```json
{
    "image": "/path/to/frame.jpg",
    "scenario_name": "ParkingExit",
    "frame_number": 123,
    "action_route": {
        "class_id": 1,
        "class_name": "Exit"
    },
    "action_speed": {
        "class_id": 5,
        "class_name": "Decelerate"
    }
}
```

## 3. Classification Label Documentation

详细标签映射请查看: **`COMMENTARY_TO_LABEL_MAPPING.md`** ⭐
- Commentary文本与分类标签的精确映射对照表
- 包含代码行引用、触发条件、实际示例
- 中英文双语说明，方便对照验证

### 核心内容

#### Action Speed Decision Flow
```
IF current_speed < 0.2 AND abs(current_speed - avg_future_target_speeds) < 0.5:
    → RemainStopped (already stopped, will remain stopped)
ELIF abs(current_speed - avg_future_target_speeds) < 0.5:
    IF avg_future_target_speeds < 0.2:
        → Stop (currently moving, need to stop now)
    ELIF avg_future_target_speeds/speed_limit > 0.71:
        → MaintainSpeed (normal speed level)
    ELSE:
        → MaintainReducedSpeed (reduced speed level)
ELIF current_speed < avg_future_target_speeds:
    → Accelerate
ELSE:
    → Decelerate
```

#### RemainStopped vs Stop (Critical Distinction)
- **RemainStopped**: `current_speed < 0.2` AND speed difference < 0.5
  - Vehicle **is already stopped** and will remain stopped
  
- **Stop**: Speed difference < 0.5 AND `avg_future_target_speeds < 0.2`
  - Vehicle **is currently moving** but needs to **stop now**

## 4. Statistics

After processing, check `classification_stats.json` for label distribution:
```bash
cat classification_output/classification_stats.json
```

Example output:
```
============================================================
Classification Statistics
============================================================
Total Samples: 10000

Action Route Distribution:
  Follow              :   7845 (78.45%)
  Exit                :    123 ( 1.23%)
  PrepareLaneChange   :    456 ( 4.56%)
  DoLaneChange        :    234 ( 2.34%)
  TurnLeft            :    567 ( 5.67%)
  TurnRight           :    543 ( 5.43%)
  Shift               :     89 ( 0.89%)
  Return              :    143 ( 1.43%)

Action Speed Distribution:
  RemainStopped       :   1234 (12.34%)
  Stop                :    456 ( 4.56%)
  MaintainSpeed       :   3456 (34.56%)
  MaintainReducedSpeed:   2345 (23.45%)
  Accelerate          :   1234 (12.34%)
  Decelerate          :   1123 (11.23%)
  WaitGap             :    152 ( 1.52%)
============================================================
```

## 5. 文档索引 (Documentation Index)

| 文档 | 用途 | 推荐场景 |
|-----|------|---------|
| **readme.md** (本文件) | 主要使用指南和命令 | 开始使用、运行脚本 |
| **README_VLA_2HEAD_CLASSIFICATION.md** 📘 | VLA 2-Head分类脚本详细说明 | 了解分类标签、命令参数、扩展方法 |
| **COMMENTARY_TO_LABEL_MAPPING.md** ⭐ | Commentary文本与标签的精确映射 | 理解标签含义、验证分类正确性、查看代码引用 |
| **VLA_3HEAD_ALTERNATIVE_DESIGN.md** | VLA架构设计文档 | 了解3/5/7-Head设计理念 |

### 常见问题快速查找

- ❓ **标签的Commentary文本是什么？** → `COMMENTARY_TO_LABEL_MAPPING.md`
- ❓ **RemainStopped和Stop有什么区别？** → `COMMENTARY_TO_LABEL_MAPPING.md` (Critical Distinctions部分)
- ❓ **如何运行分类脚本？** → `readme.md` (本文件的第2节)
- ❓ **分类条件的代码在哪一行？** → `COMMENTARY_TO_LABEL_MAPPING.md` (映射表中)
- ❓ **有哪些实际示例？** → `COMMENTARY_TO_LABEL_MAPPING.md` (使用示例部分)



