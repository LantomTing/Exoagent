# ExoAgent 设计文档（Engineering Version v1）

## 1. 文档目标

本文档定义 ExoAgent 的工程化实现方案，目标是交付一个可训练、可评估、可解释、可扩展的时序预测系统：

- 技术栈固定：`Python + PyTorch`
- 首版 Forecaster：`PatchTST`
- 架构要求：可平滑扩展到多 Backbone
- Agent 主实现：可微分门控（Differentiable）
- 预留 LLM API 策略接口（后续可插拔）

---

## 2. 需求决议（已确认）

1. 版本目标：工程可用版本（分阶段交付）
2. 技术栈：Python + PyTorch；优先支持 PatchTST
3. Agent 方案：A（可微分门控），并预留 LLM API 接口
4. 最大 Lag：默认 `K=24`，可配置搜索 `{12, 24, 48}`
5. 稀疏约束：`L1 + 熵正则`（组合）
6. 重构特征输出：`z_exog: [B, T, N]`
7. Backbone：v1 仅实现 PatchTST，架构支持后续多 Backbone
8. 指标策略：训练优化 MSE，早停 MAE，报告 MSE/MAE/RMSE/MAPE/sMAPE
9. 可解释性输出：全局变量权重、变量 Lag 分布
10. 鲁棒性：使用默认实验协议（见第 10 节）
11. 运行设备：单卡 RTX 4050（支持）

---

## 3. 系统范围

### 3.1 In Scope（v1）

- 统一数据预处理与滑窗样本构建
- 统计特征计算（相关性 + Lag 相关性）
- Exogenous Agent 的变量选择与 Lag 建模
- 特征重构与 PatchTST 预测
- 训练/评估/解释性导出完整流程
- 鲁棒性与消融实验脚本

### 3.2 Out of Scope（v1）

- 新 forecasting backbone 的算法创新
- 复杂 RL 或多智能体训练系统
- 在线学习与流式推理服务化部署

---

## 4. 总体架构

```text
Raw Data
  -> Data Module (align/impute/split/window)
  -> Statistics Module (corr + lag-corr)
  -> Exogenous Agent (var_weight + lag_prob)
  -> Feature Reconstruction (weighted lag aggregation)
  -> Forecaster Adapter (PatchTST v1)
  -> Prediction / Metrics / Interpretation Export
```

设计原则：

- 模块解耦：统计、决策、预测分离
- 接口稳定：Agent 与 Forecaster 间只通过 `z_exog` 交互
- 配置驱动：关键超参数（K、lambda、温度、阈值）可配置
- 可扩展：Backbone 通过 Adapter 注册机制新增

---

## 5. 模块设计与接口

### 5.1 Data Module

职责：

- 时间对齐（target/exog 同步）
- 缺失值处理（前向填充 + 可选均值兜底）
- 标准化（train 拟合，val/test 复用）
- 数据切分（train/val/test）
- 滑窗构建（输入窗口 `T`，预测窗 `H`）

输入：

- 原始 `y(t)`，`x_1(t)...x_N(t)`

输出：

- `y_hist: [B, T]`
- `x_hist: [B, T, N]`
- `y_true: [B, H]`

建议接口：

```python
class DataModule:
    def setup(self): ...
    def train_dataloader(self): ...
    def val_dataloader(self): ...
    def test_dataloader(self): ...
```

### 5.2 Statistics Module

职责：

- 计算 `y` 与每个 `x_i` 的 Pearson 相关系数
- 计算 `lag=0..K` 的 lag-correlation
- 输出结构化统计特征供 Agent 决策

输入：

- `y_hist: [B, T]`
- `x_hist: [B, T, N]`

输出：

- `stats: [B, N, K+2]`
- 每个变量特征：`[corr, lag0, lag1, ..., lagK]`

### 5.3 Exogenous Agent（核心）

职责：

- 基于 `stats` 输出变量重要性与 lag 分布

输入：

- `stats: [B, N, S]`，其中 `S=K+2`

输出：

- `var_weight: [B, N]`（0~1）
- `lag_prob: [B, N, K+1]`（softmax 分布）

参考结构：

```python
stats -> MLP encoder -> shared embedding
      -> var_head (sigmoid) -> var_weight
      -> lag_head (softmax) -> lag_prob
```

说明：

- `var_weight` 可用于软选择；推理阶段支持阈值化导出解释结果
- 可添加温度参数控制 `lag_prob` 峰度

### 5.4 Feature Reconstruction

职责：

- 将每个变量在不同 lag 的历史值按 `lag_prob` 加权汇聚
- 再按 `var_weight` 做变量级加权

输出：

- `z_exog: [B, T, N]`

计算示意：

1. 构造 `x_lagged: [B, T, N, K+1]`
2. `x_lag_mix = sum_k(lag_prob[...,k] * x_lagged[...,k])`
3. `z_exog = var_weight * x_lag_mix`

### 5.5 Forecaster Adapter（v1: PatchTST）

职责：

- 接收 `(y_hist, z_exog)` 并输出 `y_pred`
- 屏蔽具体 Backbone 差异，形成统一接口

统一接口：

```python
class ForecasterBase(nn.Module):
    def forward(self, y_hist, z_exog):  # -> y_pred [B, H]
        ...
```

v1 实现：

- `PatchTSTForecaster(ForecasterBase)`

扩展方式：

- `register_backbone("dlinear", DLinearForecaster)`
- 配置中切换 `model.backbone`

### 5.6 LLM Agent 预留接口（后续）

目标：

- 在不破坏主链路的前提下支持 API 决策

接口建议：

```python
class AgentPolicyBase(nn.Module):
    def forward(self, stats):  # -> var_weight, lag_prob
        ...

class DifferentiablePolicy(AgentPolicyBase): ...
class LLMPolicy(AgentPolicyBase): ...
```

说明：

- v1 默认 `DifferentiablePolicy`
- `LLMPolicy` 先保留协议与 mock 实现，不进入训练主路径

---

## 6. 训练目标与优化

总损失：

```text
L = L_pred + λ1 * L_l1 + λ2 * L_entropy
```

定义：

- `L_pred = MSE(y_pred, y_true)`
- `L_l1 = mean(|var_weight|)`（鼓励稀疏变量选择）
- `L_entropy = mean(H(lag_prob))`（可通过系数方向控制“尖锐度”）

建议默认超参：

- `λ1 = 1e-3`
- `λ2 = 1e-3`（若需更尖锐 lag，可调大）

训练策略：

- 优化器：AdamW
- 学习率调度：Cosine 或 OneCycle（二选一）
- 混合精度：开启（适配 RTX 4050）
- 梯度裁剪：`1.0`
- Early Stopping 指标：`val_MAE`

---

## 7. 指标与评估

### 7.1 指标集合

- 训练损失：MSE
- 选择最优模型：MAE（验证集）
- 测试报告：MSE / MAE / RMSE / MAPE / sMAPE

### 7.2 可解释性输出（v1 必做）

- 全局变量重要性排名：
  - `global_var_importance[i] = mean_batch_time(var_weight_i)`
- 变量 lag 分布：
  - `global_lag_dist[i, k] = mean_batch(lag_prob[i, k])`

导出格式建议：

- `artifacts/importance.csv`
- `artifacts/lag_distribution.csv`
- 可选图：bar/heatmap（png）

---

## 8. 工程结构建议

```text
exoagent/
  configs/
    default.yaml
    model/
    data/
    exp/
  data/
  src/
    data/
      datamodule.py
      transforms.py
    stats/
      correlation.py
    agent/
      policy_base.py
      differentiable_policy.py
      llm_policy.py
    reconstruction/
      lag_reconstruct.py
    forecaster/
      base.py
      patchtst_adapter.py
      registry.py
    model/
      exoagent_model.py
    train/
      trainer.py
      losses.py
      metrics.py
    eval/
      evaluate.py
      robustness.py
      ablation.py
    utils/
      seed.py
      logger.py
      io.py
  scripts/
    train.py
    eval.py
    run_ablation.py
```

---

## 9. 配置与默认参数

建议默认：

```yaml
model:
  backbone: patchtst
  input_len: 96
  pred_len: 24
  max_lag_k: 24
  agent_hidden: 128
  var_threshold: 0.5

train:
  batch_size: 32
  epochs: 50
  lr: 1e-3
  weight_decay: 1e-4
  lambda_l1: 1e-3
  lambda_entropy: 1e-3
  amp: true
  grad_clip: 1.0
  early_stop_metric: mae
  early_stop_patience: 10

exp:
  seed: 42
  k_search: [12, 24, 48]
```

RTX 4050 适配建议：

- 若 OOM：优先减小 `batch_size`，其次减小 `input_len`
- 开启 `torch.backends.cudnn.benchmark = True`

---

## 10. 实验协议（默认）

### 10.1 Benchmark

- ETTh1 / ETTh2 / Traffic / Electricity

### 10.2 Baselines

- PatchTST（无 exogenous）
- PatchTST + all exogenous
- CrossLinear（若工程中可复现）

### 10.3 Robustness（默认协议）

1. Noise Injection  
- 从标准化后的 exogenous 中随机选择 `20%` 变量  
- 加入高斯噪声 `N(0, 0.3^2)`（可调）

2. Spurious Variables  
- 额外添加 `N_spur = ceil(0.3 * N)` 个伪变量  
- 方式：随机噪声 + 与目标弱相关混合信号

比较项：

- 精度下降幅度（相对 clean 数据）
- 变量选择稳定性（重要性排序的一致性）

### 10.4 Ablation

- w/o Agent（全量变量直连）
- w/o Lag（固定 lag=0）
- w/o Sparse（去掉 `L_l1 + L_entropy`）

---

## 11. 里程碑（分阶段）

### Phase 1：MVP 可跑通（1~2 周）

- 数据管线 + PatchTST 训练闭环
- Differentiable Agent + Reconstruction
- 基础指标与解释性导出

### Phase 2：工程强化（1 周）

- 配置系统、日志、checkpoint、复现实验脚本
- 鲁棒性与消融实验脚本
- README 与参数模板

### Phase 3：扩展准备（后续）

- 多 Backbone Adapter（DLinear 等）
- LLMPolicy 实装（API 接入与缓存/失败重试）

---

## 12. 风险与对策

1. 风险：稀疏过强导致欠拟合  
对策：网格搜索 `λ1/λ2`，监控变量保留率

2. 风险：Lag 分布过于平坦，解释性弱  
对策：温度参数 + 熵系数调优

3. 风险：4050 显存压力  
对策：AMP、减 batch、梯度累积

4. 风险：LLM Agent 不可复现/成本高  
对策：v1 不进主训练链路，仅保留接口

---

## 13. 验收标准（v1）

- 能在至少一个公开数据集端到端训练并稳定收敛
- 输出完整测试指标：MSE/MAE/RMSE/MAPE/sMAPE
- 可导出变量重要性与 lag 分布文件
- 在噪声/伪相关实验中表现优于“all exogenous”基线
- 代码结构支持通过注册机制新增 Backbone

