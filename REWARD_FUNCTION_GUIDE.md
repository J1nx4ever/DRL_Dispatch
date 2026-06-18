# 奖励函数优化指南（更新版）

## 目标
实现：
1. **最小化班次内总等待时间** ⏱️
2. **班次内品位均衡** ⚖️

---

## 优化的奖励函数设计

### 核心架构：二层奖励体系

```
┌─────────────────────────────────────────────────┐
│           班次级别（Shift Level）               │
│  品位均衡度评估 × 步奖励累计 = 班次最终评分   │
└─────────────────────────────────────────────────┘
                    ↑
            品位方差小 → 系数接近1
            品位方差大 → 系数接近0

┌─────────────────────────────────────────────────┐
│         步级别（Step Level）                    │
│  奖励 = w1 × 本地队列惩罚 + w2 × 全局等待惩罚 │
└─────────────────────────────────────────────────┘
```

### 步级别奖励（每一步计算）

```python
步奖励 = w1 × 本地队列惩罚 + w2 × 全局等待惩罚
       （不包含品位惩罚）

其中：
- w1 + w2 = 1.0（两个权重在步级别归一化）
- 优化目标：选择队列短、等待少的装卸点
```

### 班次级别奖励（班次结束时计算）

```python
班次品位均衡度评分 = exp(-品位差的标准差 / 目标品位差)
                    （0到1，越接近1越均衡）

班次调整后奖励 = 班次总奖励 × (1 + w3 × (品位评分 - 1))
                其中 w3 = weight_grade_balance

含义：
- 如果品位均衡好(评分≈1)，乘数≈1，奖励不变
- 如果品位不均衡(评分≈0)，乘数≈w3，奖励被惩罚
```

### 惩罚项详解

#### 1️⃣ 本地队列惩罚 (wait_penalty) - 步级别
```python
wait_penalty = -(queue_size × 5.0 + incoming × 3.0 + travel_time)
```
- **queue_size**: 目标装卸点的排队车辆数
- **incoming**: 将要到达目标点的车辆数  
- **travel_time**: 前往该装卸点的旅行时间
- **作用**: 引导模型选择队列较短、距离较近的装卸点
- **时间尺度**: 步级别（即时反馈）

#### 2️⃣ 全局等待惩罚 (global_wait_penalty) - 步级别
```python
global_wait_penalty = -waiting_time × 0.5
```
- **waiting_time**: 当前全局累计等待时间
- **系数**: 0.5（与等待时间量纲匹配）
- **作用**: 直接优化全局等待时间指标
- **时间尺度**: 步级别（即时反馈）

#### 3️⃣ 品位均衡评分 (grade_balance_score) - 班次级别
```python
品位均衡评分 = exp(-品位差标准差 / 1.0)

品位差标准差 = std(|grade_gap_1|, |grade_gap_2|, ..., |grade_gap_n|)
              其中n = 班次内的步数
```
- **计算时机**: 班次结束时
- **评分范围**: 0到1（越接近1越均衡）
- **作用**: 评估班次内品位波动，调整班次最终评分
- **时间尺度**: 班次级别（整体评估）

---

## 推荐的权重配置方案

### 权重含义说明

- **weight_local_wait**: 步级别，本地队列选择的权重（推荐 0.4-0.6）
- **weight_global_wait**: 步级别，全局等待时间的权重（推荐 0.2-0.4）  
- **weight_grade_balance**: 班次级别，品位均衡的调整系数（推荐 0.2-0.5）

⚠️ 注意：weight_local_wait + weight_global_wait + weight_grade_balance = 1.0

### 方案1️⃣：优先最小化等待时间（推荐）
```python
weight_local_wait = 0.5        # 步级别：60% 本地队列 + 40% 全局等待
weight_global_wait = 0.2
weight_grade_balance = 0.3     # 班次级别：品位均衡系数
```
**适用场景**: 等待时间是首要关注，品位次要  
**预期效果**: 等待时间↓↓，品位差异→班次级别评估  
**说明**: 步级别重点优化选择，班次级别适度考虑品位

### 方案2️⃣：平衡两个目标
```python
weight_local_wait = 0.4        # 步级别：57% 本地队列 + 43% 全局等待
weight_global_wait = 0.3
weight_grade_balance = 0.3     # 班次级别：品位均衡系数
```
**适用场景**: 既要控制等待，也要保证品位均衡  
**预期效果**: 等待时间↓，品位差异↓  
**说明**: 步级别平衡两个目标，班次级别中等考虑品位

### 方案3️⃣：强调品位均衡（班次级别）
```python
weight_local_wait = 0.4        # 步级别：57% 本地队列 + 43% 全局等待
weight_global_wait = 0.3
weight_grade_balance = 0.5     # 班次级别：品位均衡系数
```
**适用场景**: 品位均衡要求高  
**预期效果**: 等待时间↓，品位方差↓  
**说明**: 步级别平衡等待，班次级别强调品位均衡

---

## 使用方法

### 切换权重配置
在 `serve.py` 的主函数中修改权重：

```python
# 取消注释你要使用的配置
# 选项1：优先最小化等待时间
# weight_local_wait, weight_grade_balance, weight_global_wait = 0.5, 0.3, 0.2

# 选项2：平衡等待和品位均衡
# weight_local_wait, weight_grade_balance, weight_global_wait = 0.4, 0.3, 0.3

# 选项3：强调品位均衡（班次级别）
# weight_local_wait, weight_grade_balance, weight_global_wait = 0.4, 0.5, 0.3

# 当前激活配置
weight_local_wait, weight_grade_balance, weight_global_wait = 0.5, 0.3, 0.2
```

### 自定义权重
可以根据实际需求自定义权重（务必保证和为1.0）：

```python
weight_local_wait = 0.4
weight_global_wait = 0.3
weight_grade_balance = 0.3
# 验证
assert abs((weight_local_wait + weight_global_wait + weight_grade_balance) - 1.0) < 1e-6
```

---

## 系数调整建议

### 步级别系数（fine-tuning）

如果训练结果不理想，可尝试调整各惩罚项的系数：

| 惩罚项 | 当前系数 | 想减少该项影响 | 想增加该项影响 |
|------|--------|------------|------------|
| queue_size | 5.0 | 降低到 3.0 | 提升到 8.0 |
| incoming | 3.0 | 降低到 1.5 | 提升到 5.0 |
| travel_time | 1.0 (隐式) | 不调整 | 不调整 |
| waiting_time | 0.5 | 降低到 0.2 | 提升到 1.0 |

**调整示例**：如果等待时间仍在增加，可尝试：
```python
# 在 step() 方法中修改
global_wait_penalty = -waiting_time * 1.0  # 从0.5增加到1.0
```

### 班次级别系数

品位均衡的目标值和评估敏感度：

```python
# 在 __init__ 中修改
self.target_grade_balance = 1.0  # 品位差目标值，越小越严格
                                  # 默认1.0表示允许±1.0的品位差
                                  # 改为0.5表示更严格的要求
```

**调整示例**：如果品位很难均衡，降低要求：
```python
self.target_grade_balance = 2.0  # 允许更大的品位差
```

---

## 监控和评估

### TensorBoard 监控指标

训练过程中在 TensorBoard 中可以看到：

```
reward/（步级别）
  ├─ wait_penalty           # 本地队列惩罚
  ├─ global_wait_penalty    # 全局等待惩罚
  └─ step_total             # 步总奖励（不含品位）

waiting/（步级别）
  └─ total_time             # 全局等待时间（关键指标⭐）

custom_metrics/（步级别）
  ├─ grade_gap_abs          # 品位差绝对值
  └─ progress               # 进度

shift/（班次级别，关键指标）
  ├─ avg_waiting_time       # 班次平均等待时间 ⭐
  ├─ final_waiting_time     # 班次结束时等待时间
  ├─ final_production       # 班次最终产量
  ├─ grade_mean             # 班次品位差平均值
  ├─ grade_std              # 班次品位差标准差 ⭐
  ├─ grade_variance         # 班次品位差方差
  ├─ grade_balance_score    # 品位均衡度评分(0-1) ⭐
  ├─ total_reward           # 班次原始奖励
  └─ adjusted_reward        # 班次调整后奖励（含品位调整）
```

启动 TensorBoard：
```bash
tensorboard --logdir ./ppo_mine_tensorboard/
```

### 关键监控指标解读

**班次级别指标（最重要）**：
1. `shift/avg_waiting_time` - 班次内平均等待时间，**越低越好** ⭐
2. `shift/grade_std` - 品位差标准差，**越低越均衡** ⭐
3. `shift/grade_balance_score` - 品位均衡评分 (0-1)，**越接近1越均衡** ⭐
4. `shift/adjusted_reward` - 班次调整后奖励，反映最终效果

### 评估指标
**优化成功的标志**：
- ✅ 班次平均等待时间持续下降（avg_waiting_time ↓）
- ✅ 品位差标准差在可控范围（grade_std < 2.0）
- ✅ 品位均衡评分 > 0.7
- ✅ 班次调整后奖励持续增长

---

## 高级调优技巧

### 1. 调整品位均衡严格度
初期训练时可放松品位要求，后期逐渐提高：

```python
# 前期（0-50k步）
self.target_grade_balance = 2.0  # 宽松，focus on waiting time

# 后期（50k-100k步）
self.target_grade_balance = 1.0  # 中等
# 或继续训练时修改再重启
```

### 2. 班次级别权重动态调整
根据训练进度调整品位权重的影响：

```python
# 在 __init__ 中添加进度跟踪
self.timesteps_done = 0

# 在 step 中
progress_ratio = self.timesteps_done / total_steps
# 早期：少考虑品位，后期：多考虑品位
effective_grade_balance = self.weight_grade_balance * progress_ratio
```

### 3. 条件奖励调整
根据当前状态动态调整权重：

```python
# 在步级别中
if waiting_time > threshold:
    # 等待时间过高，临时增强全局等待权重
    local_weight = 0.4
    global_weight = 0.6
else:
    # 等待时间合理，恢复正常权重
    local_weight = self.weight_local_wait
    global_weight = self.weight_global_wait
```

---

## 常见问题

**Q: 为什么品位评估放在班次级别而不是步级别？**  
A: 因为品位均衡是一个"长期指标"，不应该每步都惩罚。班次级别评估能更好地捕捉整体均衡度（通过方差），避免对短期波动的过度惩罚。

**Q: 本地队列惩罚和全局等待惩罚有什么区别？**  
A: 本地队列（wait_penalty）：决策时的瞬时信息，引导选择短队列、距离近的点。全局等待（global_wait_penalty）：系统级的累计指标，反映整体效果。

**Q: 如何理解品位均衡评分公式？**  
A: `exp(-std / 1.0)` 是高斯衰减函数。
   - std=0（完美均衡）→ 评分≈1.0
   - std=1.0（目标值）→ 评分≈0.37
   - std=2.0 → 评分≈0.14
   - std=3.0 → 评分≈0.05

**Q: 权重和为1.0有什么意义？**  
A: 这样可以直观理解权重的相对重要性，也便于权重的解释和调整。

**Q: 训练过程中可以改权重吗？**  
A: 可以，但建议：
  1. 先用一个权重配置训练足够步数（至少50k）
  2. 再用新权重微调（继续学习）
  3. 避免频繁切换，影响收敛性

**Q: 为什么我的品位始终不均衡？**  
A: 可能原因：
  1. 品位均衡权重太低 → 增加 weight_grade_balance
  2. 目标值设置太严格 → 提高 self.target_grade_balance
  3. 问题本身难以解决 → 检查仿真设置或装卸点配置
  
**Q: 等待时间反而增加了怎么办？**  
A: 尝试以下步骤：
  1. 增加 global_wait_penalty 的系数（从0.5→1.0）
  2. 增加 weight_global_wait 权重（从0.2→0.3）
  3. 检查仿真是否正常运行

---

## 总结

✨ **核心设计（与用户需求匹配）**：

| 需求 | 实现方式 | 在哪一层 |
|------|---------|--------|
| **班次内等待时间最短** | 本地队列 + 全局等待惩罚 | 步级别 ⏱️ |
| **品位均衡** | 班次内品位差的方差评估 | 班次级别 ⚖️ |

✅ **优化流程**：

1. **步级别**：Agent做选择决策，优化队列短/距离近/等待少 → 积累小的奖励
2. **班次级别**：计算班次内品位方差 → 生成均衡评分 → 调整班次总奖励
3. **TensorBoard**：监控两个级别的关键指标

🚀 **推荐起始配置**：
```python
weight_local_wait = 0.5      # 步级别：优先选择决策
weight_global_wait = 0.2     # 步级别：全局等待优化
weight_grade_balance = 0.3   # 班次级别：适度考虑品位均衡
```

📊 **关键监控指标**：
- `shift/avg_waiting_time` ← 班次平均等待时间
- `shift/grade_std` ← 品位差标准差（均衡度）
- `shift/grade_balance_score` ← 品位均衡评分 (0-1)

建议从推荐配置开始训练50k步，观察TensorBoard中的band位差标准差变化，再根据效果调整权重。
