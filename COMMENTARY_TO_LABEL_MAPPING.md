# Commentary Text to Classification Label Mapping

## 从代码中的Commentary直接映射到分类标签

本文档展示了 `carla_commentary_generator.py` 中生成的 commentary 文本与**3-Head分类标签**的精确对应关系。

---

## Action Route 映射表

| Class | Label | 代码中的Commentary文本 | 代码位置 | 触发条件 |
|-------|-------|---------------------|---------|---------|
| 0 | Follow | `"Follow the route."` | Line 567 | 默认动作 |
| 1 | Exit | `"Exit the parking lot."` | Line 572 | ParkingExit场景 + y距离 > 1.5m |
| 2 | PrepareLaneChange | `"Prepare to do a lane change."` | Line 576 | 换道命令 + 距离 < 20m |
| 3 | DoLaneChange | `"Do a lane change."` | Line 578 | 换道命令 + 距离 < 10m |
| 4 | TurnLeft | `"Turn left."` | Line 581 | 左转命令 + 距离 < 20m |
| 5 | TurnRight | `"Turn right."` | Line 584 | 右转命令 + 距离 < 20m |
| 6 | Shift | `templates['shift_right']` + `" to make space for the traffic that invades the lane because of the traffic cones."` | Lines 918-921 | InvadingTurn场景 + changed_route |
| 7 | Return | `templates['go_back']` | Lines 939-942 | future_org_route = True (返回原路线) |

**注意**: 换道判断顺序很重要 - 必须先检查 < 20m (Prepare)，再检查 < 10m (Do)

---

## Action Speed 映射表

| Class | Label | 代码中的Commentary文本 | Template Key | 代码位置 | 触发条件 |
|-------|-------|---------------------|-------------|---------|---------|
| 0 | RemainStopped | `"Remain stopped."` | `templates['remain_stopped'][0]` | Lines 675-679 | current_speed < 0.2 且速度差 < 0.5 |
| 1 | Stop | `"Stop."` | `templates['stop_now'][0]` | Lines 683-686 | 速度差 < 0.5 且 avg_future < 0.2 |
| 2 | MaintainSpeed | `"Maintain speed."` | `templates['maintain_speed'][0]` | Lines 687-692 | 速度差 < 0.5 且 avg_future/limit > 0.71 |
| 3 | MaintainReducedSpeed | `"Maintain the reduced speed."` | `templates['maintain_reduced_speed'][0]` | Lines 693-698 | 速度差 < 0.5 且 avg_future/limit ≤ 0.71 |
| 4 | Accelerate | `"Accelerate."` | `templates['accelerate'][0]` | Lines 699-703 | current_speed < avg_future_target_speeds |
| 5 | Decelerate | `"Decelerate."` | `templates['decelerate'][0]` | Lines 704-709 | current_speed > avg_future_target_speeds |
| 6 | WaitGap | `templates['wait_gap']` + route_change | `templates['wait_gap'][0]` | Lines 922-928 | 特殊场景：换道时等待间隙 |

**关键区别**:
- **RemainStopped**: 已经停止 (current_speed < 0.2)
- **Stop**: 正在移动但需要停止 (avg_future < 0.2)

---

## Reason Speed 映射表 (10 Classes)

| Class | Label | 语义说明 | 代码中的reason_speed文本示例 | 代码位置 | 关键触发条件 |
|-------|-------|---------|---------------------------|---------|-------------|
| 0 | ClearedStopSign | 刚通过停止标志，正在加速 | `"since the junction is clear and the stop sign has been cleared"` | Lines 750-760 | stop_sign + distance<5m + 正在加速 |
| 1 | PreventCollision | 避免与车辆碰撞 | `"to prevent collision with the {vehicle}"` | Lines 762-781 | vehicle_hazard=True |
| 2 | AvoidCrossingWalker | 避让横穿行人 | `"due to the pedestrian crossing the path"` | Lines 783-793 | walker_hazard=True |
| 3 | StayBehindVehicle | 跟随/避让车辆 | `"to stay behind the white sedan"` / `"to follow the blue car"` | Lines 807-834 | speed_reduced_by vehicle类型 |
| 4 | StayBehindNonVehicle | 受交通控制影响 | `"due to the red traffic light in 12.5 meters"` / `"due to the stop sign"` | Lines 836-854 | speed_reduced_by 交通灯/标志/施工 |
| 5 | GreenLight | 绿灯，可以通行 | `"because the traffic light is green"` | Lines 857-865 | traffic_light=Green |
| 6 | DriveThroughJunction | 正在驶过路口 | `"to drive through the junction"` | Lines 868-870 | is_in_junction + 不减速 |
| 7 | ReachTargetSpeed | 达到目标/限速 | `"to drive with the target speed"` / `"to reach the speed limit"` | Lines 873-875 | 无障碍物 + 非维持状态 |
| 8 | MaintainCurrentSpeed | 保持当前速度 | `""` (空字符串) | Line 873 | maintain=True + 无特殊原因 |
| 9 | NoSpecificReason | 无特殊原因/默认 | `"."` (仅句号) | 默认 | 其他所有情况 |

**判断优先级** (按if-elif-else顺序):
1. **ClearedStopSign** (最高优先级，Lines 750)
2. **PreventCollision** (vehicle_hazard, Lines 762)
3. **AvoidCrossingWalker** (walker_hazard, Lines 783)
4. **StayBehindVehicle** / **StayBehindNonVehicle** (speed_reduced_by, Lines 797)
5. **GreenLight** (traffic_light=Green, Lines 857)
6. **DriveThroughJunction** (in_junction, Lines 868)
7. **ReachTargetSpeed** / **MaintainCurrentSpeed** (默认逻辑, Lines 873)
8. **NoSpecificReason** (最低优先级，默认)

**关键区别**:
- **StayBehindVehicle**: 前方车辆导致速度调整 (vehicle类型)
- **StayBehindNonVehicle**: 交通控制设施导致速度调整 (交通灯/标志/施工)
- **MaintainCurrentSpeed**: 速度保持不变且无特殊原因
- **NoSpecificReason**: 其他未分类情况

**注意**: 原始代码中的 `JunctionAwareness` (Line 877-879) 实际上是附加到其他reason后面的说明文字（使用`+=`追加），而非独立的分类类别，因此在10类系统中被移除。

---

## Template 来源文件

所有 templates 来自: `/datashare/hin4sgh/simlingo_vlx/data/augmented_templates/commentary_subsentence.json`

加载方式 (Line 141-143):
```python
template_file = f"/datashare/hin4sgh/simlingo_vlx/data/augmented_templates/commentary_subsentence.json"
with open(template_file, 'r') as f:
    self.templates = ujson.load(f)
```

---

## 使用示例：从Commentary推断分类

### 示例 1: "Follow the route. Decelerate to stay behind the white car in 12.5 meters."
- **Action Route**: Class 0 (Follow) - "Follow the route."
- **Action Speed**: Class 5 (Decelerate) - "Decelerate"
- **Reason Speed**: Class 3 (StayBehindVehicle) - "to stay behind the white car"

### 示例 2: "Exit the parking lot. Accelerate to reach the speed limit."
- **Action Route**: Class 1 (Exit) - "Exit the parking lot."
- **Action Speed**: Class 4 (Accelerate) - "Accelerate"
- **Reason Speed**: Class 7 (ReachTargetSpeed) - "to reach the speed limit"

### 示例 3: "Prepare to do a lane change. Remain stopped due to the red traffic light in 8.3 meters."
- **Action Route**: Class 2 (PrepareLaneChange) - "Prepare to do a lane change."
- **Action Speed**: Class 0 (RemainStopped) - "Remain stopped"
- **Reason Speed**: Class 4 (StayBehindNonVehicle) - "due to the red traffic light"

### 示例 4: "Turn left. Stop due to the red traffic light in 5.2 meters."
- **Action Route**: Class 4 (TurnLeft) - "Turn left."
- **Action Speed**: Class 1 (Stop) - "Stop"
- **Reason Speed**: Class 4 (StayBehindNonVehicle) - "due to the red traffic light"

### 示例 5: "Follow the route. Maintain speed."
- **Action Route**: Class 0 (Follow) - "Follow the route."
- **Action Speed**: Class 2 (MaintainSpeed) - "Maintain speed"
- **Reason Speed**: Class 8 (MaintainCurrentSpeed) - 无特殊原因

### 示例 6: "Follow the route. Maintain the reduced speed to stay behind the vehicle."
- **Action Route**: Class 0 (Follow) - "Follow the route."
- **Action Speed**: Class 3 (MaintainReducedSpeed) - "Maintain the reduced speed"
- **Reason Speed**: Class 3 (StayBehindVehicle) - "to stay behind the vehicle"

### 示例 7: "Follow the route. Accelerate because the traffic light is green."
- **Action Route**: Class 0 (Follow) - "Follow the route."
- **Action Speed**: Class 4 (Accelerate) - "Accelerate"
- **Reason Speed**: Class 5 (GreenLight) - "because the traffic light is green"

### 示例 8: "Follow the route. Decelerate to prevent collision with the black sedan."
- **Action Route**: Class 0 (Follow) - "Follow the route."
- **Action Speed**: Class 5 (Decelerate) - "Decelerate"
- **Reason Speed**: Class 1 (PreventCollision) - "to prevent collision"

---

## 验证方法

如果你有生成的commentary数据，可以通过以下方式验证分类的正确性：

1. **提取commentary的开头部分** (action_route)
   - 如果以 "Follow the route" 开头 → Class 0
   - 如果以 "Exit the parking lot" 开头 → Class 1
   - 如果以 "Prepare to do a lane change" 开头 → Class 2
   - 等等...

2. **提取commentary中的速度动作词** (action_speed)
   - 如果包含 "Remain stopped" → Class 0
   - 如果包含 "Stop." (单独的Stop) → Class 1
   - 如果包含 "Maintain speed" (不是reduced) → Class 2
   - 如果包含 "Maintain the reduced speed" → Class 3
   - 如果包含 "Accelerate" → Class 4
   - 如果包含 "Decelerate" → Class 5
   - 如果包含 "Wait for a gap" → Class 6

3. **提取commentary中的原因说明** (reason_speed)
   - 如果包含 "cleared" + "stop sign" → Class 0 (ClearedStopSign)
   - 如果包含 "prevent collision" → Class 1 (PreventCollision)
   - 如果包含 "walker" / "pedestrian" + "crossing" → Class 2 (AvoidCrossingWalker)
   - 如果包含 "stay behind" / "follow" + vehicle词 → Class 3 (StayBehindVehicle)
   - 如果包含 "due to" + "traffic light" / "stop sign" → Class 4 (StayBehindNonVehicle)
   - 如果包含 "traffic light is green" → Class 5 (GreenLight)
   - 如果包含 "drive through the junction" → Class 6 (DriveThroughJunction)
   - 如果包含 "target speed" / "speed limit" → Class 7 (ReachTargetSpeed)
   - 如果reason_speed为空字符串 → Class 8 (MaintainCurrentSpeed)
   - 其他情况 → Class 9 (NoSpecificReason)

---

## 完整的Commentary结构

完整commentary格式 (Line 955):
```python
commentary = f'{action_route} {action_speed}{reason_speed}{post_comment}.'
```

**组成部分**:
1. `action_route`: 路线动作 (8类)
2. `action_speed`: 速度动作 (7类)
3. `reason_speed`: 速度原因说明 (10类，可提取为分类)
4. `post_comment`: 额外注意事项 (可选)

**示例完整commentary**:
```
"Follow the route. Decelerate to stay behind the white sedan in 15.3 meters. Pay attention to the walker and brake if necessary."
│                  │          │                                              │ │                                                      │
action_route       action_speed reason_speed                                  post_comment
(Class 0: Follow)  (Class 5)    (Class 3: StayBehindVehicle)
```

---

## 重要提示

1. ✅ **所有标签都直接来自代码** - 没有任何自创类别
2. ✅ **Commentary文本与分类标签一一对应** - 可用于验证
3. ✅ **判断顺序严格遵循代码逻辑** - 确保100%一致性
4. ✅ **Reason Speed新增11类分类** - 解释"为什么采取速度动作"
5. ⚠️ **Template内容可能有多个变体** - 使用 `[0]` 获取第一个变体
6. ⚠️ **WaitGap会覆盖其他速度分类** - 在特定route change场景下
7. ⚠️ **Reason Speed有优先级** - ClearedStopSign > PreventCollision > ... > NoSpecificReason

---

## 相关文档

- **`README_VLA_2HEAD_CLASSIFICATION.md`** - 3-Head分类器完整使用文档
- **`vla_2head_classification.py`** - 分类标注工具源代码
- **`carla_commentary_generator.py`** - 原始commentary生成器（逻辑来源）

````
