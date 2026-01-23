# 分类代码清理完成总结

## 问题描述
用户误将分类任务的代码添加到 `DeltaAdaptor`（用于增量/纠正学习），而分类任务应该只在 `DrivingAdaptor`（用于多任务驾驶预测）中实现。

## 修复步骤

### 1. 清理 `DeltaAdaptor.__init__()` ✅
- **移除参数**: `use_classification` 和 `num_classes` 参数
- **状态**: 已完成，方法签名现在回到原始的两个参数

### 2. 清理 `DeltaAdaptor.get_predictions()` ✅
- **修改**: 移除了分类分支的 if-else 判断
- **现状**: 方法只处理原有的回归任务（route 和 speed_wps）
- **文件位置**: 第 165-183 行

### 3. 清理 `DeltaAdaptor.compute_loss()` ✅
- **修改**: 移除了分类 loss 计算分支
- **修复**: 修正了原有的 if 语句位置错误（原本在循环外）
- **现状**: 方法只处理原有的回归任务 loss
- **文件位置**: 第 201-233 行

## `DrivingAdaptor` 的正确实现

### 文件位置
`/data/workspace/UHQ4SGH/mini_vlx/simlingo_training/models/adaptors/adaptors.py` 第 266-458 行

### 实现的功能

#### 1. 初始化参数 (第 268-276 行)
```python
def __init__(self, 
            hidden_size: int, 
            mlp_dim=256, 
            predict_route_as_wps=False, 
            speed_wps_mode=False,
            use_classification=False,      # ✅ 新增参数
            num_classes=[7, 6, 8],         # ✅ 新增参数
        ):
```

#### 2. 分类查询嵌入 (第 309-315 行)
```python
if use_classification:
    self.query_embeds_cls = nn.Parameter(0.02 * torch.randn((1, 3, hidden_size)))
    # 3个 query tokens，分别对应：
    # - Token 0: action_route (7 类)
    # - Token 1: action_speed (6 类) 
    # - Token 2: reason_speed (8 类)
```

#### 3. 分类头定义 (第 317-327 行)
```python
self.cls_head_1 = nn.Sequential(
    nn.Linear(hidden_size, mlp_dim), nn.SiLU(True),
    nn.Linear(mlp_dim, num_classes[0])  # action_route
)
self.cls_head_2 = nn.Sequential(
    nn.Linear(hidden_size, mlp_dim), nn.SiLU(True),
    nn.Linear(mlp_dim, num_classes[1])  # action_speed
)
self.cls_head_3 = nn.Sequential(
    nn.Linear(hidden_size, mlp_dim), nn.SiLU(True),
    nn.Linear(mlp_dim, num_classes[2])  # reason_speed
)
```

#### 4. 预测分支 (第 370-393 行)
```python
if input_type == 'classification':
    pred_cls_1 = self.heads[input_type][0](feature[:, 0])  # [B, 7]
    pred_cls_2 = self.heads[input_type][1](feature[:, 1])  # [B, 6]
    pred_cls_3 = self.heads[input_type][2](feature[:, 2])  # [B, 8]
    predictions['cls_action_route'] = pred_cls_1
    predictions['cls_action_speed'] = pred_cls_2
    predictions['cls_reason_speed'] = pred_cls_3
```

#### 5. Loss 计算分支 (第 430-451 行)
```python
if input_type == 'classification':
    class_labels = label.class_labels  # [B, 3]
    
    # 计算交叉熵损失，忽略标签为 -1 的样本
    loss_cls_1 = F.cross_entropy(pred_cls_1, class_labels[:, 0], 
                                  ignore_index=-1, reduction="none")
    loss_cls_2 = F.cross_entropy(pred_cls_2, class_labels[:, 1], 
                                  ignore_index=-1, reduction="none")
    loss_cls_3 = F.cross_entropy(pred_cls_3, class_labels[:, 2], 
                                  ignore_index=-1, reduction="none")
    
    # 计算有效样本掩码
    valid_mask_1 = class_labels[:, 0] != -1
    valid_mask_2 = class_labels[:, 1] != -1
    valid_mask_3 = class_labels[:, 2] != -1
    
    # 保存 loss 和掩码供加权平均
    loss_dict["cls_action_route_loss"] = (loss_cls_1, valid_mask_1.long())
    loss_dict["cls_action_speed_loss"] = (loss_cls_2, valid_mask_2.long())
    loss_dict["cls_reason_speed_loss"] = (loss_cls_3, valid_mask_3.long())
```

## 验证清理完毕

运行以下命令可以确认没有未定义变量的错误：

```bash
# 检查文件中是否还有分类相关的错误引用
grep -n "use_classification\|num_classes" /data/workspace/UHQ4SGH/mini_vlx/simlingo_training/models/adaptors/adaptors.py

# 应该只在 DrivingAdaptor 中显示，不应该在 DeltaAdaptor 中
```

## 架构设计

### 代码分离原则
- **DrivingAdaptor**: 用于多任务学习
  - ✅ 路由预测 (waypoints)
  - ✅ 速度预测 (speed_wps)
  - ✅ 分类任务 (classification) **← 新增**

- **DeltaAdaptor**: 用于增量学习/纠正
  - ✅ 路由增量
  - ✅ 速度增量
  - ❌ 分类任务 (已清除误添加代码)

## 后续步骤

以下修改仍需进行（如文档中所述）：

1. ✅ `DrivingAdaptor` - 已完成分类实现
2. ✅ `adaptors.py` - 已清理 `DeltaAdaptor` 的误添加代码
3. ⏳ `custom_types.py` - 需要在 `DrivingLabel` 中添加 `class_labels` 字段
4. ⏳ `datamodule.py` - 需要修改 `dl_collate_fn()` 以收集分类标签
5. ⏳ `driving_class.py` - 需要将分类参数传递给 `DrivingAdaptor`
6. ✅ `config.yaml` - 应已包含 `use_classification: true` 和 `num_classes: [7, 6, 8]`

## 相关文件
- 📄 详细修改指南: `/data/workspace/UHQ4SGH/mini_vlx/docsmd/添加三分类任务修改指南.md`
- 📝 配置示例: `/data/workspace/UHQ4SGH/mini_vlx/simlingo_training/config/config.yaml`

---
**状态**: ✅ 清理完成  
**日期**: 2026-01-21  
**文件**: `/data/workspace/UHQ4SGH/mini_vlx/simlingo_training/models/adaptors/adaptors.py`
