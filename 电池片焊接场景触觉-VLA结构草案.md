# 电池片焊接场景触觉-VLA结构草案

## 1. 目标

本文档只针对一个具体场景：

**电池片焊接前后的夹持、定位与稳定接触控制。**

这里不追求通用灵巧操作，而是针对当前最现实的任务需求，给出一个：

- 小而稳
- 易训练
- 易部署
- 与现有 VLA 兼容

的触觉-VLA结构草案。

---

## 2. 场景假设

默认当前任务满足以下条件：

- 主要使用拇指和食指
- 每根手指触觉为 `12 x 6`
- 触觉数据稀疏，存在大量 `0`
- 电池片脆弱，重点是避免过力和滑移
- 视觉负责全局定位
- 触觉负责接触后的局部闭环修正

这个场景与轴孔装配不同，不需要先重点解决复杂接触几何和插入力路径，而更强调：

- 是否接触到
- 是否夹稳
- 是否打滑
- 是否过力

---

## 3. 设计原则

这一版设计遵循以下原则：

1. 不把原始触觉矩阵直接拼进 VLA 主干。
2. 不把触觉做成大量 prefix tokens。
3. 先做一个小型触觉编码器 `Enc_tac`。
4. 触觉优先做 action-side residual control。
5. 触觉负责接触后微调，不替代 VLA 负责整条动作生成。

---

## 4. 总体结构

推荐结构如下：

```text
base/wrist image + language + robot state
    -> pi0.5 / VLA
    -> a_vla(chunk)

thumb/index tactile sequence
    -> Enc_tac
    -> z_tac
    -> TacHead
        1) contact_state
        2) slip_score
        3) overforce_score
        4) Δa_tac

a_exec = current_step(a_vla) + g_t * Δa_tac
safety layer(contact/slip/overforce) -> limit / pause / retry
```

解释：

- `VLA` 负责视觉语言条件下的大动作规划
- `Enc_tac` 负责从两指触觉中提取低维稳定表示
- `TacHead` 负责判断接触状态并输出局部修正动作
- `safety layer` 负责异常处理

---

## 5. 为什么第一版不走 SigLIP 图像 token 路线

虽然触觉矩阵也能被看成“图”，但在这个场景下不建议第一版直接走 SigLIP 图像 token 路线。

原因：

1. `12 x 6` 分辨率太小，天然不像普通图像。
2. 数据稀疏，视觉 patch 化收益有限。
3. 数据量相对有限，直接走大视觉编码器容易过拟合。
4. 电池片任务核心是接触稳定性，而不是复杂视觉语义。

因此这一版更适合：

- 触觉先专门编码
- 输出少量低维表示
- 在动作侧融合

---

## 6. 输入定义

## 6.1 原始输入

使用两根手指：

- `thumb_matrix`
- `index_matrix`

每根手指：

- 大小为 `12 x 6`

时间窗口：

- 最近 `H = 8` 帧

每帧建议构造 4 个通道：

- `P`：原始压力
- `M`：接触 mask
- `D`：时间差分
- `L`：对数压缩

因此单帧每指输入大小为：

```text
4 x 12 x 6
```

整个窗口的输入为：

```text
2 fingers x 8 frames x 4 x 12 x 6
```

## 6.2 额外统计特征

建议额外拼接轻量统计量：

- thumb 总压力
- index 总压力
- thumb 峰值压力
- index 峰值压力
- thumb 激活 taxel 数
- index 激活 taxel 数
- thumb `CoP_x, CoP_y`
- index `CoP_x, CoP_y`
- 双指总压力差
- 双指 `CoP` 相对偏移

建议总共整理成：

- `stats_16`

---

## 7. 触觉编码器草案

## 7.1 每指共享编码器

建议两根手指共享一个小 CNN 编码器。

```text
FingerEncoder(shared):
  Conv2d(4, 16, kernel=3, pad=1) + SiLU
  Conv2d(16, 32, kernel=3, pad=1) + SiLU
  Flatten
  Linear(32*12*6, 64)
```

输出：

- 每帧每指 `64` 维

## 7.2 时间聚合

每一帧先把：

- 拇指特征 `64`
- 食指特征 `64`
- 统计特征 `16`

拼接得到：

```text
frame_feat = 144 dim
```

然后使用一个小型时序聚合模块：

```text
GRU(input_size=144, hidden_size=128, num_layers=1)
```

最终取最后时刻 hidden state：

```text
z_tac_global = 128
```

这是第一版推荐的全局触觉表示。

---

## 8. TacHead 输出定义

对于电池片场景，建议 TacHead 输出 4 类信息。

## 8.1 接触状态

```text
contact_state ∈ {
  no_contact,
  soft_contact,
  stable_grasp,
  slip_risk,
  over_force
}
```

## 8.2 滑移分数

```text
slip_score ∈ [0, 1]
```

## 8.3 过力分数

```text
overforce_score ∈ [0, 1]
```

## 8.4 residual 动作

第一版建议只输出少量修正自由度：

```text
Δa_tac = [Δgripper, Δz, Δx_small]
```

解释：

- `Δgripper`：夹紧/放松修正
- `Δz`：上下轻微补偿
- `Δx_small`：可选的小前后补偿

第一版不建议给太多自由度。

---

## 9. 与 VLA 的结合方式

## 9.1 第一版推荐：action-side fusion

第一版不建议让触觉深度参与 VLA 主干 attention。

推荐采用：

```text
a_exec(t) = a_vla_step(t) + g_t * Δa_tac(t)
```

其中：

- `a_vla_step(t)`：VLA 当前执行步动作
- `Δa_tac(t)`：触觉 residual
- `g_t`：门控

## 9.2 门控建议

建议规则式门控：

- `no_contact` -> `g_t = 0.0`
- `soft_contact` -> `g_t = 0.3`
- `stable_grasp` -> `g_t = 0.6`
- `slip_risk` -> `g_t = 0.8`

注意：

- `over_force` 不应通过增大 `g_t` 解决
- `over_force` 应直接走 `safety layer`

---

## 10. Safety Layer 设计

安全层要独立于门控。

建议至少包含：

- 峰值压力超阈值 -> 立即减力或暂停
- 连续滑移 -> 触发重夹或重试
- 连续空抓 -> 回退并重新对准
- 传感器异常 -> 丢弃当前触觉帧并报警

在这个场景下，安全层的重要性非常高。

---

## 11. 如果后续一定要做 tactile tokens

如果后续要研究“触觉 token 参与 VLA 训练”，建议也不要大规模展开。

推荐方式：

```text
z_tac_global(128) -> projector -> 2 tactile tokens
```

也就是说：

- 整个触觉窗口先压缩成一个全局表示
- 再变成 `2` 个 prefix tactile tokens

可以粗略理解为：

- `token_1`：接触强度/夹持稳定性
- `token_2`：双指相对接触几何/滑移趋势

但这建议作为第二版研究结构，而不是第一版上线结构。

---

## 12. 参数量预估

推荐控制在很小的量级。

### 12.1 编码器本体

- `FingerEncoder(shared)`：约 `0.15M ~ 0.3M`
- `GRU`：约 `0.1M ~ 0.2M`

### 12.2 输出头

- `contact/slip/overforce/residual` heads：约 `0.05M ~ 0.2M`

### 12.3 总量

整个：

- `Enc_tac + TacHead`

建议控制在：

```text
0.3M ~ 0.8M
```

这个规模适合机器人本机高频部署。

---

## 13. 训练建议

建议分三步训练。

## 13.1 第一步：纯触觉预训练

目标：

- `contact_state`
- `slip_score`
- `overforce_score`

这一阶段先验证触觉是否有可分性。

## 13.2 第二步：触觉局部策略训练

输入：

- `z_tac + robot_state`

输出：

- `Δgripper`
- `Δz`
- `Δx_small`

训练方式：

- 行为克隆
- 基于接触段切片

## 13.3 第三步：与 VLA 结合

第一版建议：

- 冻结 VLA 主干
- 只训练：
  - `Enc_tac`
  - `TacHead`
  - `gating`
  - `safety rules`

---

## 14. 为什么这个结构适合电池片焊接

因为当前场景的核心不是复杂语义理解，而是：

- 轻接触
- 稳定夹持
- 防打滑
- 防压坏

因此最合适的结构不是“大而全的多模态主干融合”，而是：

- 小型触觉编码器
- 小型局部策略
- 与 VLA 并联修正

这能更快回答工程问题，也更容易稳定上线。

---

## 15. 推荐的第一版实现总结

如果只做电池片焊接场景，第一版建议固定为：

1. 只用拇指和食指触觉
2. 使用 `H=8` 帧窗口
3. 每帧使用 `P / M / D / L` 四通道
4. 用共享小 CNN + GRU 提取 `z_tac_global = 128`
5. 输出：
   - `contact_state`
   - `slip_score`
   - `overforce_score`
   - `Δgripper, Δz, Δx_small`
6. 采用 action-side fusion：

```text
a_exec(t) = a_vla_step(t) + g_t * Δa_tac(t)
```

7. 独立设置安全层

---

## 16. 一句话总结

**电池片焊接场景的第一版最优先结构，不是把触觉深度塞进 VLA 主干，而是让触觉先经过一个小型专用编码器，输出稳定的低维表示，并作为高频 residual 控制分支去修正 VLA 的当前执行步。**

