# ExoAgent

ExoAgent 是一个围绕“可解释外生变量注入”的时序预测实验框架，当前实现以 PatchTST 为主干，已完成 **Step20** 全链路回归验证闭环（训练、评估、可解释性、鲁棒性、消融）。  
项目当前默认策略路径为 `DifferentiablePolicy`，并保留 `LLMPolicy` 的 mock 接口（默认关闭真实 API）。

## 1. 项目目标

- 输入：目标序列 `y(t)` 与外生序列 `x_1(t)...x_N(t)` 的历史窗口。
- 输出：目标未来步长 `pred_len` 的预测 `y_pred`。
- 核心思路：
  - 先计算 `y_hist` 与 `x_hist` 的滞后相关统计。
  - 由 `Agent` 输出每个变量权重 `var_weight` 与滞后分布 `lag_prob`。
  - 重建外生特征 `z_exog`（可解释的 lag-weight 聚合）。
  - 送入 Forecasting backbone 生成最终预测。

## 2. 代码结构

```text
configs/
  default.yaml
  model/
  data/
  exp/
data/
  raw/ETTh1/ETTh1.csv   # 当前基线数据源
src/
  data/                # 对齐、清洗、切窗
  stats/               # lag 相关统计
  agent/               # policy 抽象与实现
  reconstruction/      # 外生特征重构
  forecaster/          # Forecaster 接口 + PatchTST 适配/注册
  model/               # ExoAgentModel 端到端拼装
  train/               # 损失、指标、Trainer
  eval/                # 评估、鲁棒性、消融
  utils/               # 配置/随机种子/logger/io
scripts/
  train.py             # Step4~19 各阶段 smoke + 训练入口
  eval.py              # Step15~17 评估、解释、鲁棒性
  run_ablation.py      # Step18 消融独立入口
  step20_regression.py # Step20 统一回归套件
memory-bank/
  architecture.md
  design-document.md
  implementation-plan.md
  execution-checklist.md
  progress.md
  tech-stack.md
artifacts/              # 训练和评估产物
```

## 3. 当前状态

- 架构阶段：`Step20` 已完成（回归验收通过）。
- Backbone：默认 `patchtst`，注册机制支持扩展（`src/forecaster/registry.py`）。
- Policy：默认 `differentiable`（可切换为 `llm` mock）。
- 数据基线：`ETTh1`。
- 训练硬件约束与建议：默认 `batch_size=32`，支持 OOM 时自动半减重试（step20/train14）。

## 4. 配置说明

配置采用分层合并：`configs/default.yaml -> configs/model|data|train|exp 子配置 -> CLI 覆盖`。

- 模型配置：`configs/model/patchtst.yaml`
  - `input_len`, `pred_len`, `max_lag_k`
  - `backbone`, `agent_hidden`, `var_threshold`
  - `policy_type` (`differentiable` / `llm`) 与 `use_llm_policy`
- 数据配置：`configs/data/etth1.yaml`
  - `raw_path`, `target_col`, `exog_cols`, `time_col`
  - 时间缺失修补、时间频率补齐、train/val/test 比例
- 训练配置：`configs/train/default.yaml`
  - `epochs`, `batch_size`, `lr`, `weight_decay`
- 运行配置：`configs/exp/default.yaml`
  - `seed`, `k_search`, 多种子设置

覆盖示例：

```bash
python scripts/train.py --set model.max_lag_k=24 --set model.agent_hidden=128 --set train.batch_size=16
```

## 5. 快速开始

### 5.1 环境与依赖

```bash
python -m pip install -r requirements.txt
```

### 5.2 基础预览（无需完整训练）

```bash
python scripts/train.py --step4-dry-run
python scripts/train.py --step6-dry-run --input-len 96 --pred-len 24
python scripts/train.py --step11-dry-run --input-len 16 --pred-len 8
```

### 5.3 正式训练与评估（v1 主链路）

```bash
python scripts/train.py --step14-train --step13-epochs 3 --input-len 96 --pred-len 24 --batch-size 32
python scripts/eval.py --input-len 96 --pred-len 24 --batch-size 32
```

> `scripts/eval.py` 中的评估与鲁棒性/解释性开关可独立触发（见下文）。

### 5.4 一键回归（推荐）

```bash
python scripts/step20_regression.py --step20-train-epochs 3 --input-len 96 --pred-len 24 --batch-size 32
```

该命令按统一入口输出：
- `artifacts/metrics.json`, `artifacts/metrics.csv`
- `artifacts/importance.csv`, `artifacts/lag_distribution.csv`
- `artifacts/robustness.json`
- `artifacts/ablation.json`
- `artifacts/step20_report.json`

## 6. 命令映射（常用）

- 训练阶段入口：`scripts/train.py`
  - `--step14-train`（含 AMP、梯度裁剪、OOM fallback）
  - `--policy-type llm|differentiable`（切换策略）
  - `--summary-only`（仅打印有效配置）
- 评估阶段入口：`scripts/eval.py`
  - 无参数默认执行 Step15 指标导出（`metrics.json` / `metrics.csv`）
  - `--step16-interpretability`（可解释性导出）
  - `--step17-robustness`（噪声/伪变量鲁棒性）
- Step18 消融：`scripts/run_ablation.py`
  - `--include-full`
  - `--ablation-seeds`、`--ablation-output-prefix` 等
- 一键回归：`scripts/step20_regression.py`
  - `--no-train`, `--skip-robustness`, `--skip-ablation`, `--skip-interpretability`

## 7. 核心数据流

```text
Raw Data
  -> Data Module (align/impute/split/window)
  -> Stats Module (corr + lag-corr)
  -> Agent Policy (var_weight, lag_prob)
  -> Feature Reconstruction (z_exog)
  -> Forecaster Adapter (PatchTST)
  -> Prediction + Metrics + Reports
```

关键张量约定：
- `y_hist: [B, T]`, `x_hist: [B, T, N]`, `y_true: [B, H]`
- `stats: [B, N, K+2]`（含 corr 与 lag-corr）
- `var_weight: [B, N]`, `lag_prob: [B, N, K+1]`
- `z_exog: [B, T, N]`, `y_pred: [B, H]`

## 8. 模块说明（短注）

- `src/data`：时间对齐、缺失处理、滑窗生成（支持窗口化输入与目标切片）
- `src/stats`：Pearson + 滞后相关统计
- `src/agent`：`AgentPolicyBase` + `DifferentiablePolicy` + `LLMPolicy(mock)`
- `src/reconstruction`：按 lag 概率加权并按变量权重重构外生特征
- `src/forecaster`：统一 `ForecasterBase` 与 PatchTST 适配，支持注册扩展
- `src/model`：`ExoAgentModel` 串起 stats / policy / reconstruct / forecaster
- `src/train`：`compute_loss`、指标、Trainer（early stop、AMP、checkpoint）
- `src/eval`：测试集评估、鲁棒性、消融、可解释性导出

## 9. 实验产物与复现

默认 `artifacts/` 下文件名为：
- `checkpoints/step13/best.pt` 或 `checkpoints/step20/best.pt`
- `metrics.json`, `metrics.csv`
- `importance.csv`, `lag_distribution.csv`
- `robustness.json`, `ablation.json`
- `step20_report.json`

## 10. 开发提示

- 当前实现可作为 Step21 的“真实 LLM 客户端接入”预留点。
- 代码与文档更新建议按 `memory-bank` 流程记录，尤其是里程碑更迭时同步 `architecture.md` 与 `progress.md`。
