# Progress Log (Append-Only)

## Logging Policy
- 本文件采用 append-only 记录方式。
- 允许新增条目，不允许删除或改写历史条目的事实内容。
- 如需更正历史错误，只能追加 `Correction` 条目说明修正原因与影响。

---

## 2026-04-24 - Step 1 Completed

### Scope
- 执行实施计划 Step 1：初始化项目骨架（仅创建目录与空模块文件）。
- 明确约束：未开始 Step 2。

### What Was Done
- 创建目录：
  - `configs/`
  - `configs/model/`
  - `configs/data/`
  - `configs/exp/`
  - `data/`
  - `src/`
  - `src/data/`
  - `src/stats/`
  - `src/agent/`
  - `src/reconstruction/`
  - `src/forecaster/`
  - `src/model/`
  - `src/train/`
  - `src/eval/`
  - `src/utils/`
  - `scripts/`

- 创建空文件：
  - `configs/default.yaml`
  - `src/data/datamodule.py`
  - `src/data/transforms.py`
  - `src/stats/correlation.py`
  - `src/agent/policy_base.py`
  - `src/agent/differentiable_policy.py`
  - `src/agent/llm_policy.py`
  - `src/reconstruction/lag_reconstruct.py`
  - `src/forecaster/base.py`
  - `src/forecaster/patchtst_adapter.py`
  - `src/forecaster/registry.py`
  - `src/model/exoagent_model.py`
  - `src/train/trainer.py`
  - `src/train/losses.py`
  - `src/train/metrics.py`
  - `src/eval/evaluate.py`
  - `src/eval/robustness.py`
  - `src/eval/ablation.py`
  - `src/utils/seed.py`
  - `src/utils/logger.py`
  - `src/utils/io.py`
  - `scripts/train.py`
  - `scripts/eval.py`
  - `scripts/run_ablation.py`

### Verification Status
- 用户已确认 Step 1 验证通过。
- 通过条件：目录与文件清单与 `memory-bank/design-document.md` 约定一致。

### Handoff Notes
- 下一步应执行 Step 2（配置系统：默认配置 + 分组配置 + CLI 覆盖）。
- 本条目仅包含骨架搭建，不含业务逻辑实现。

---

## 2026-04-24 - Step 2 Completed

### Scope
- 执行实施计划 Step 2：建立配置系统（默认配置、分组配置、命令行覆盖）。
- 明确约束：未开始 Step 3。

### What Was Implemented
- 新增/更新配置文件：
  - `configs/default.yaml`
  - `configs/model/patchtst.yaml`
  - `configs/data/etth1.yaml`
  - `configs/train/default.yaml`
  - `configs/exp/default.yaml`

- 新增配置加载模块：
  - `src/utils/config.py`
  - 能力：
    - 加载基础配置。
    - 按分组配置合并。
    - 支持 dotlist 覆盖。
    - 导出最终 YAML 配置。

- 更新验证入口：
  - `scripts/train.py`
  - 能力：
    - `--config` 指定入口配置文件。
    - `--set key=value` 多次覆盖参数。
    - 打印最终合并后的配置结果。

- 新增依赖文件：
  - `requirements.txt`

### Verification Status
- 用户在本地 conda 环境验证通过（`omegaconf==2.3.0`）。
- 验证证据显示：`python scripts/train.py` 能输出完整合并配置。
- 覆盖优先级满足预期：默认 + 分组 + CLI 覆盖。

### Handoff Notes
- 下一步从 Step 3 开始：随机种子、设备选择、AMP 开关、日志初始化。
- Step 2 仅完成配置系统，不包含训练逻辑实现。

---

## 2026-04-24 - Step 3 Completed

### Scope
- 执行实施计划 Step 3：实现随机种子、设备选择、AMP 开关、日志初始化。
- 明确约束：未开始 Step 4。

### What Was Implemented
- 新增/实现：
  - `src/utils/seed.py`
    - `set_global_seed(seed, deterministic=True)`：统一设置 Python / NumPy / Torch 随机种子。
    - `pick_device(prefer_cuda=True)`：自动选择 `cuda` 或 `cpu`。
    - `amp_enabled(device, enabled_in_config)`：根据设备与配置判定 AMP 是否启用。
  - `src/utils/logger.py`
    - `setup_logger(output_dir, logger_name, level)`：初始化控制台 + 文件日志，输出到 `artifacts/run.log`。

- 更新：
  - `scripts/train.py`
    - 加载配置后执行运行时初始化（seed/device/AMP/logger）。
    - 输出运行摘要（python 可执行路径、设备、AMP 状态、cudnn 设置、随机指纹）。
    - 支持 `--summary-only` 快速复现验证。

### Verification Status
- 用户已确认 Step 3 验证通过。
- 验证方式：同配置运行两次，关键摘要一致（含随机指纹），并产生日志文件 `artifacts/run.log`。

### Handoff Notes
- 下一步从 Step 4 开始：Data Module 时间对齐、缺失处理、基础清洗。
- Step 3 已形成统一运行初始化入口，后续训练/评估脚本可复用。

## 2026-04-27 - Step 4 Completed

### Scope
- 执行实施计划 Step 4：实现时间对齐与缺失处理、基础清洗，并能输出处理摘要。
- 明确约束：未进入 Step 5（数据切分与滑窗）。

### What Was Implemented
- 新增并实现 `src/data/transforms.py`：
  - 时间列解析与非法时间戳过滤。
  - 时间去重（保留最后一条）与排序。
  - 自动时间索引补齐（可配置，默认打开）。
  - 数值列强制转数值与缺失填补策略（`ffill_bfill` + `mean/fill` fallback）。
  - 处理摘要（原始/去重后行数、缺失前后、补齐量）返回。
- 新增并实现 `src/data/datamodule.py`：
  - `DataModule.from_dict` 与 `DataModule.load`。
  - 基于 `configs/data/*.yaml` `alignment` 与 `missing` 配置执行数据清洗。
  - 提供 `summary_text` 输出 Step 4 报告。
- 更新 `configs/data/etth1.yaml`：
  - 新增 `alignment.add_missing_time` 与 `missing.strategy/fallback` 默认值。
- 更新 `scripts/train.py`：
  - 新增 `--step4-dry-run`，用于单独验证数据对齐/清洗摘要。

### Verification Status
- 用户本地样例验证通过：含重复时间戳、非法时间戳、时间戳缺口与字段缺失值的数据可成功对齐、补齐并输出摘要。
- 与实现计划一致输出包含：
  - 时间轴对齐前后行数变化。
  - 缺失值补齐前后与补齐数量。
- 通过标准：目标序列与外生变量时间轴对齐，缺失处理按配置执行。

### Handoff Notes
- 下一个里程碑：Step 5（数据切分与滑窗）与 Step 4 可复用接口衔接。

---

## 2026-04-27 - Step 5 Completed

### Scope
- 执行实施计划 Step 5：实现时间序列数据切分与滑动窗口构建，支持 Step 5 smoke 运行。

### What Was Implemented
- 补强 `src/data/datamodule.py` 配置兼容层：
  - 兼容 OmegaConf `AnyNode` 及其包装属性的数值提取。
  - 新增数值转换路径，确保 `train_ratio`/`val_ratio`/`test_ratio` 能稳定转为 `float`。
- `DataModule.from_dict` 继续返回 `DataModuleConfig` 与 window 构建能力。
- `scripts/train.py --step5-dry-run` 在 `input_len=96/pred_len=24/batch_size=32` 下可正常执行。

### Verification Status
- 本地验证通过（用户提供命令）：
  - `python scripts/train.py --step5-dry-run --input-len 96 --pred-len 24 --batch-size 32`
  - 成功输出 `step5_split=train/val/test` 及形状信息。
  - 成功输出 `step5_train_batch0_shapes`，说明窗口与 batch 可正常构建。

### Handoff Notes
- Step 4 与 Step 5 均通过 smoke 路径联通验证（Step 5 调用链路内含 `load -> split -> window -> dataloader`）。
- 下一步推进：Step 6（Statistics Module）。

---

## 2026-04-28 - Step 6 Completed

### Scope
- 执行实施计划 Step 6：实现 Statistics Module（Pearson 相关 + lag=0..K 相关统计），并产出 `stats:[B, N, K+2]`。

### What Was Implemented
- 新增 `src/stats/correlation.py`：
  - 增加 `compute_stats`（主入口）和 `compute_stats_array`。
  - 支持输入 `y_hist: [B, T]`、`x_hist: [B, T, N]`、`max_lag_k`。
  - 输出 `stats:[B, N, K+2]`，按 `[corr, lag0, ..., lagK]` 组织。
  - 使用 NaN-safe 的 Pearson 相关计算，缺失或方差退化时返回 0。
  - 增加输入形状校验与 `max_lag_k` 边界校验。
- 新增 `scripts/train.py --step6-dry-run`：
  - 基于 `cfg.model.max_lag_k` 调用 `compute_stats`。
  - 在 train/val/test split 上输出 `stats_shape`，用于 smoke 验证。

### Verification Status
- 用户侧 Step6 dry-run 验证通过：
  - `python scripts/train.py --step6-dry-run --input-len 96 --pred-len 24 --batch-size 32 --set model.max_lag_k=24`  
    - `step6_split=train stats_shape=(12075, 6, 26)`
    - `step6_split=val stats_shape=(1623, 6, 26)`
    - `step6_split=test stats_shape=(3365, 6, 26)`
  - `python scripts/train.py --step6-dry-run --input-len 96 --pred-len 24 --batch-size 32 --set model.max_lag_k=12`  
    - `step6_split=train stats_shape=(12075, 6, 14)`
    - `step6_split=val stats_shape=(1623, 6, 14)`
    - `step6_split=test stats_shape=(3365, 6, 14)`
- 本地补充 `compute_stats` 合成数据快速测试通过（方向性与 lag 变化趋势与构造关系一致）。

### Handoff Notes
- Step6 通过 shape 校验与 smoke 验证，统计模块已接入 Step6 入口。
- 下一步推进：Step 7（AgentPolicy 抽象层）。

## 2026-04-28 - Step 7 Completed

### Scope
- 执行实施计划 Step7：建立 `AgentPolicy` 抽象层，并完成策略实现一致性验证。
- 明确约束：未开始 Step8（未对策略主体参数训练逻辑做接入）。

### What Was Done
- 实现 `src/agent/policy_base.py`：
  - 新增统一抽象基类 `AgentPolicyBase`（继承 `nn.Module` + `ABC`）。
  - 统一约定输入为 `stats: Tensor[B, N, K+2]`，输出为 `var_weight: Tensor[B, N]` 与 `lag_prob: Tensor[B, N, K+1]`。
  - 增加输入校验（张量类型/维度/最后一维长度）与输出一致性校验（形状、lag 归一化）。
- 实现 `src/agent/differentiable_policy.py`：
  - 实现 `DifferentiablePolicy`，包含共享 encoder（`LazyLinear`）与 `var_head`、`lag_head`。
  - `var_weight` 使用 sigmoid 到 [0,1]，`lag_prob` 使用 softmax 归一化。
- 实现 `src/agent/llm_policy.py`：
  - 实现 v1 mock 的 `LLMPolicy`，不接外部 API，按统计特征给出可复现输出。
  - `var_weight = sigmoid(corr)`，`lag_prob = softmax(lag_scores / temperature)`。
- 扩展 `scripts/train.py` 增加 Step7 验证入口：
  - `--step7-dry-run`
  - `--policy-type`（`differentiable` / `llm`）
  - `--policy-temperature`
  - 输出 `step7_policy` 行，打印 `stats/var_weight/lag_prob` 形状与 `lag_prob_sum_minmax`。

### Verification Status
- 用户侧验收命令：
  - `python scripts/train.py --step7-dry-run --input-len 96 --pred-len 24 --set model.max_lag_k=24 --batch-size 32`
  - `python scripts/train.py --step7-dry-run --policy-type llm --policy-temperature 1.0 --set model.max_lag_k=24`
- 验证结果均通过：
  - 两种策略均成功执行；
  - 输出 `stats_shape=(12075, 6, 26)`；
  - `var_weight_shape=(12075, 6)`；
  - `lag_prob_shape=(12075, 6, 25)`；
  - `lag_prob_sum_minmax=(1.000000,1.000000)`，满足 Step7 接口一致性要求。

### Handoff Notes
- Step7 已完成，且策略接口已通过 smoke 测试可统一调用。
- 下一步保持暂停于 Step8 前，等你验收后再继续。

## 2026-04-28 - Step 8 Completed

### Scope
- 执行实施计划 Step8：实现 Differentiable Agent 主体（共享编码器 + `var_weight` / `lag_prob` 输出头）。
- 明确约束：未开始 Step9（Feature Reconstruction）。

### What Was Done
- 强化 `src/agent/differentiable_policy.py` 实现：
  - 从 `LazyLinear` 扩展为可配多层共享编码器；
  - 增加 `ReLU + LayerNorm + optional Dropout` 的层级；
  - 保留 `var_head(sigmoid)` 与 `lag_head(softmax)` 两头输出；
  - 维持 `stats [B, N, K+2] -> [B, N] / [B, N, K+1]` 的 Step8 主体映射。
- 强化 `src/agent/policy_base.py` 验证：
  - 加入 `stats/outputs` 有限性检查（防 NaN/Inf）；
  - 增加 `var_weight` 数值范围检查（必须在 `[0,1]`）；
  - 保留 `lag_prob` 行归一化校验。
- 新增 Step8 验证入口 `scripts/train.py`：
  - 增加 `--step8-dry-run`；
  - 增加 `--step8-batch`、`--step8-vars`、`--step8-seed`；
  - 输出 `step8_policy=differentiable` 与 `var_weight` / `lag_prob` 关键数值范围与归一化结果。

### Verification Status
- 用户侧验收命令：
  - `python scripts/train.py --step8-dry-run --set model.max_lag_k=24 --step8-batch 256 --step8-vars 6`
- 关键输出：
  - `stats_shape=(256, 6, 26)`；
  - `var_weight_shape=(256, 6)`；
  - `lag_prob_shape=(256, 6, 25)`；
  - `var_weight_min=0.138204`、`var_weight_max=0.847344` 且 `var_weight_valid_range=True`；
  - `lag_prob_sum_minmax=(1.000000,1.000000)`。
- 通过标准：`var_weight` 在 `[0,1]`，`lag_prob` 在 lag 维度归一化且前向结构可正常运行。

### Handoff Notes
- Step8 已通过 Step8-dry-run 验收；
- 下一步目标进入 Step9（Feature Reconstruction）。

## 2026-04-28 - Step 9 Completed

### Scope
- 执行实施计划 Step 9：实现 Feature Reconstruction（lag 重构 + `var_weight` 过滤），并接入 Step9 smoke 验证。
- 明确约束：未开始 Step 10（Forecaster 接口与 PatchTST 适配）。

### What Was Implemented
- 新增 `src/reconstruction/lag_reconstruct.py` 重构函数 `reconstruct_exogenous`：
  - 输入：`x_hist [B, T, N]`、`var_weight [B, N]`、`lag_prob [B, N, K+1]`。
  - 输出：`z_exog [B, T, N]`。
  - 行为：构造 lag 候选（lag=0..K）、按 `lag_prob` 在 lag 维加权、再按 `var_weight` 逐变量缩放。
  - 增加输入校验（维度匹配、有限值、`lag_prob` 行归一化、`var_weight` 在 `[0,1]`）。
- 扩展 `scripts/train.py`：
  - 新增 `--step9-dry-run`。
  - Step9 包含人工可验小样本（`max_abs_err=0.00000000`）与完整训练 split 链路 smoke。
  - full smoke 打通 `DataModule -> compute_stats -> policy -> reconstruct_exogenous`。

### Verification Status
- 用户已执行以下命令并确认通过：
  - `python scripts/train.py --step9-dry-run --input-len 16 --pred-len 8 --set model.max_lag_k=4 --set model.agent_hidden=32`
- 关键输出与预期一致：
  - `step9_manual_check max_abs_err=0.00000000`（手工公式对齐）
  - `step9_split=train z_exog_shape=(12171, 16, 6)`
  - `stats_shape=(12171, 6, 6)`（`K+2`）
  - `var_weight_shape=(12171, 6)`，`lag_prob_shape=(12171, 6, 5)`（`K+1`）
  - `z_exog_minmax=(-15.197037,15.882042)`

### Handoff Notes
- Step9 已通过 smoke 验证；
- 下一步保持在 Step 10 前，等待继续按计划推进。

## 2026-04-28 - Step 10 Completed

### Scope
- 执行实施计划 Step10：实现 Forecaster 统一接口与 PatchTST 适配。
- 明确约束：未开始 Step11（端到端组装）。

### What Was Implemented
- 新增 `src/forecaster/base.py`：
  - 建立 `ForecasterBase` 统一接口：`forward(y_hist, z_exog) -> y_pred`。
  - 统一约定输入输出形状 `[B, T] -> [B, T, N] -> [B, H]`。
- 新增 `src/forecaster/patchtst_adapter.py`：
  - 实现 `PatchTSTForecaster(ForecasterBase)`，完成 `y_hist + z_exog` 的前向路径。
- 新增 `src/forecaster/registry.py`：
  - 实现 `register_backbone / get_forecaster / create_forecaster / available_backbones`。
  - 默认注册 `patchtst -> PatchTSTForecaster`。
- 扩展 `scripts/train.py`：
  - 新增 `--step10-dry-run`；
  - 增加 `--forecaster-hidden`、`--forecaster-dropout`；
  - 验证 `registry` 可见性、单样本前向与 train split 全链路输出。

### Verification Status
- 用户侧验收命令：
  - `python scripts/train.py --step10-dry-run --input-len 16 --pred-len 8 --set model.max_lag_k=4 --set model.agent_hidden=32`
- 关键输出与预期一致：
  - `step10_backbones=['patchtst']`
  - `step10_manual_forecaster pred_shape=(1, 8) forecast_name=patchtst`
  - `step10_split=train ... y_pred_shape=(12171, 8)` 且 `y_true_shape=(12171, 8)`
  - `registry_contains_patchtst=True`

### Handoff Notes
- Step10 已通过 smoke 验证；
- 下一步目标：Step11（端到端前向组装）。

## 2026-04-28 - Step 11 Completed

### Scope
- 执行实施计划 Step11：组装 ExoAgentModel 端到端前向（Data -> Stats -> Policy -> Reconstruction -> Forecaster）。
- 明确约束：未开始 Step12。

### What Was Implemented
- 实现 `src/model/exoagent_model.py`：
  - 新增 `ExoAgentModel`，在前向中完成：
    - `y_hist/x_hist` 输入校验与类型检查；
    - 基于 `stats` 的统计计算；
    - 按配置切换策略（`differentiable`/`llm`）生成 `var_weight` 与 `lag_prob`；
    - 调用重建模块生成 `z_exog`；
    - 调用注册化 Forecaster 输出 `y_pred`。
  - 增加 `var_threshold` 支持（按阈值对 `var_weight` 做掩蔽）。
- 扩展 `scripts/train.py`：
  - 新增 `--step11-dry-run`。
  - Step11 冒烟打印 `y_pred` 与中间中间张量形状。

### Verification Status
- 用户执行验证命令成功：
  - `python scripts/train.py --step11-dry-run --input-len 16 --pred-len 8 --set model.max_lag_k=4 --set model.agent_hidden=32`
- 关键输出满足 Step11 验收：
  - `y_pred_shape=(12171, 8)`，与 `pred_len=8` 对齐；
  - 中间输出包含：
    - `stats_shape=(12171, 6, 6)`
    - `var_weight_shape=(12171, 6)`
    - `lag_prob_shape=(12171, 6, 5)`
    - `z_exog_shape=(12171, 16, 6)`

### Handoff Notes
- Step11 已完成，且端到端前向路径可执行；
- 下一步继续 Step12（损失与指标模块）。

## 2026-04-28 - Step 12 Completed (Verified)

### Scope
- 执行实施计划 Step12：实现损失函数与指标模块（MSE + L1 + 熵正则 + MSE/MAE/RMSE/MAPE/sMAPE），并通过 Step12 线下验证。
- 明确约束：继续停留在 Step12，不进入 Step13。

### What Was Done
- 完成 `src/train/losses.py`：
  - 实现并稳固 `compute_loss(y_pred, y_true, var_weight=None, lag_prob=None, ...)`；
  - 保持输出字段 `pred`、`l1`、`entropy`、`total`；
  - 支持独立开关 `enable_pred`、`enable_l1`、`enable_entropy`；
  - 增加输入校验与 NaN/Inf 防护；
  - 对 `lag_prob` 做行归一化后计算熵，提升数值稳定性。
- 完成 `src/train/metrics.py`：
  - 实现 `mse/mae/rmse/mape/smape`；
  - 统一形状、空张量、有限值校验；
  - `mape/smape` 加入 `eps` 防护。
- 完成 `scripts/train.py` Step12 dry-run 更新：
  - 新增 `--step12-disable-pred`；
  - Step12 默认开关改为读取 `cfg.train.use_pred/use_l1/use_entropy`；
  - 与 CLI 开关联动，兼容 `--step12-disable-*`。
- 更新配置项：
  - `configs/train/default.yaml` 新增 `use_pred`、`use_l1`、`use_entropy` 默认值（均为 `true`）。

### Verification Status
- `python scripts/train.py --step12-dry-run` 在用户环境下已通过验证，输出如下核心结果：
  - `step12_metrics=mse=0.50000000 mae=0.66666669 rmse=0.70710677 mape=0.26249999 smape=0.27921847`
  - `step12_losses=pred=0.50000000 l1=0.30000001 entropy=0.55563337 total=0.50085562`
  - `step12_manual_check=... loss_ok=True` 且无异常抛出。
- 用户确认 Step12 已通过验收。

### Handoff Notes
- Step12 已完成且验证通过；
- 下一步保持在 Step13 前，先不进入训练循环实现。

## 2026-04-28 - Step 13 Completed

### Scope
- 执行实施计划 Step13：实现训练循环、验证、checkpoint 与基于 `val_MAE` 的早停。
- 明确约束：基于 `scripts/train.py --step13-train` 验证通过，不再进入 Step14。

### What Was Done
- 实现 `src/train/trainer.py`：
  - 新增 `ExoAgentTrainer`，包含：
    - 训练/验证 epoch 迭代；
    - `train` 与 `val` 阶段指标统计；
    - `ExoAgentLoss` 损失接入；
    - `val_MAE` 基础的早停策略；
    - `best.pt` checkpoint 保存与回加载。
  - 增加梯度裁剪、早停计数器与训练日志输出。
- 扩展 `src/model/exoagent_model.py`：
  - 增加 `forward_with_intermediates(y_hist, x_hist) -> (y_pred, var_weight, lag_prob)`；
  - 保持 `forward()` 兼容返回 `y_pred`。
- 扩展 `scripts/train.py`：
  - 新增 `--step13-train`、`--step13-epochs`、`--step13-checkpoint-dir`；
  - Step13 运行后输出 `step13_train_done`（`epochs_run`/`best_epoch`/`best_val_mae`/`early_stopped`/`checkpoint`）。
- 修复 Step13 首次运行时 `ExoAgentLoss` 返回值使用方式不一致导致的运行时错误（tuple 解包后读取）。

### Verification Status
- 本地验证命令：
  `python scripts/train.py --step13-train --step13-epochs 3 --input-len 16 --pred-len 8 --set model.max_lag_k=4 --set model.agent_hidden=32 --set train.early_stop_patience=1`
- 关键输出：
  - 能连续输出 `step13_checkpoint_saved` 与 `step13_epoch=...`；
  - `best_val_mae` 随 epoch 下降；
  - 结果汇总：`step13_train_done epochs_run=3 best_epoch=3 best_val_mae=0.866099 early_stopped=False checkpoint=artifacts\\checkpoints\\step13\\best.pt`。
- 结论：训练循环、验证、checkpoint 与早停可运行（在该设置下未触发早停）。

### Handoff Notes
- Step13 已通过实施验证。
- 下一步可继续 Step14（混合精度与显存保护策略）。

## 2026-04-28 - Step 14 Completed (Verified)

### Scope
- 执行实施计划 Step14：实现混合精度训练、梯度裁剪与 OOM 降级保护。
- 明确约束：基于 Step14 训练入口与 Step13 主训练链路接入，不进入 Step15。

### What Was Done
- 更新 `src/train/trainer.py`：
  - `TrainerConfig` 增加 `use_amp`；
  - `ExoAgentTrainer` 增加 `torch.cuda.amp.GradScaler`/`autocast` 路径（AMP）；
  - 训练阶段在 AMP 下使用 `scaler.scale().backward()`，并在 `unscale_` 后执行梯度裁剪；
  - 保持非 AMP 分支的现有更新逻辑不变。
- 更新 `scripts/train.py`：
  - 新增 `--step14-train`；与 Step13 共用训练主流程；
  - 新增 OOM 失败重试逻辑：检测到 OOM 时清理缓存，`batch_size` 缩半重试（直到可运行）；
  - 训练成功汇总输出带 `batch_size` 与 `amp_enabled`。
- 训练验收（用户已执行）：
  - 先后输出 `step13_checkpoint_saved`、`step13_epoch` 指标行；
  - 收敛阶段 `step14_train_done` 成功生成，`best_val_mae=1.325955`、`epochs_run=3`、`checkpoint=artifacts\checkpoints\step13\best.pt`、`batch_size=32`、`amp_enabled=False`。

### Verification Status
- 通过：`--step14-train` 已成功完成并输出训练摘要（无中断退出）。
- 观察：当前环境日志出现 `torch.cuda.amp.GradScaler` 和 `torch.cuda.amp.autocast` 的 FutureWarning，属于 API 兼容提示，不影响本次训练成功。

### Handoff Notes
- Step14 验证通过后，当前阶段可推进 Step15（评估与结果导出）。
- 建议下一次小步优化：将 AMP API 迁移至 `torch.amp` 命名空间以消除未来版本兼容告警。
## 2026-04-28 - Step 15 Completed (Verified)

### Scope
- 执行实施计划 Step15：测试集评估与统一指标导出（`metrics.json`、`metrics.csv`）。

### What Was Done
- 新增评估实现与 CLI 入口：
  - `src/eval/evaluate.py`：
    - 新增 `evaluate_test_set(...)`，支持从 `test_dataloader` 执行模型前向评估；
    - 计算 `MSE/MAE/RMSE/MAPE/sMAPE` 并汇总；
    - 新增 `save_evaluation_reports(...)`，导出 `metrics.json` 与 `metrics.csv`；
    - 支持 checkpoint 自动加载。
  - `scripts/eval.py`：
    - 新增 Step15 CLI（配置、覆盖参数、checkpoint 路径、batch-size、`--force-cpu`、`--summary-only`）；
    - 支持 `--agent-hidden`；
    - 输出 `step15_eval_done ...` 统一日志行；
    - 默认导出到 `artifacts/metrics.json` 和 `artifacts/metrics.csv`（可通过 `--output-dir` 覆盖）。
  - `src/utils/io.py`：
    - 新增 `ensure_dir`、`dump_json`、`dump_metrics_csv` 用于通用导出。
- 兼容性改动（避免 Step14 检查点加载不一致）：
  - `src/train/trainer.py` 保存 checkpoint 时新增 `model_config` 元数据；
  - `src/eval/evaluate.py` 加载 checkpoint 时优先使用 checkpoint 中 `model_config`（无则回退），并处理 state_dict 形状不匹配问题。

### Verification Status
- 已按用户命令执行：
  - `python scripts/eval.py --config configs/default.yaml --batch-size 32 --set model.agent_hidden=32`
- 输出确认：
  - 命令返回 `step15_eval_done ...`；
  - 生成 `json=artifacts\metrics.json`、`csv=artifacts\metrics.csv`；
  - 指标字段包含 `mse/mae/rmse/mape/smape`。
- 结论：Step15 评估与导出流程可执行，评估命令通过验证。

### Handoff Notes
- 后续建议：在 `reporting` 层可补充 MAPE 的数值稳健策略（可选），并按计划继续 Step16。

## 2026-04-28 - Step 16 Completed (Verified)

### Scope
- 执行实施计划 Step16：导出全局变量重要性与 lag 分布到 `artifacts`。
- 明确约束：不进入 Step17，保留解释性导出独立验证通过后再继续。

### What Was Implemented
- 扩展评估链路输出可解释性中间结果：
  - `src/eval/evaluate.py`：
    - 新增 Step16 解耦结果结构 `InterpretabilityOutput`；
    - `evaluate_test_set(...)` 新增 `export_interpretability` 开关；
    - 采用 `forward_with_intermediates` 在 `test` split 汇总 `var_weight` 与 `lag_prob`；
    - 生成 `global_var_importance` 与 `global_lag_distribution`（按样本平均）并进行行归一性校验。
  - `src/utils/io.py`：
    - 新增 `dump_importance_csv(...)` 与 `dump_lag_distribution_csv(...)`；
    - 均采用显式列头结构，支持分析消费。
- 更新评估 CLI：
  - `scripts/eval.py`：
    - 新增 `--step16-interpretability` 开关；
    - 新增 `--interpretability-output-prefix`；
    - Step15 成功完成后打印 `step16_interpretability_done` 并输出生成文件路径。
- 输出文件落盘：
  - `artifacts/importance.csv`
  - `artifacts/lag_distribution.csv`

### Verification Status
- 用户侧验收命令：
  - `python scripts/eval.py --step16-interpretability --set model.max_lag_k=24 --set model.agent_hidden=128 --input-len 96 --pred-len 24`
- 核心输出确认：
  - `step15_eval_done ...`
  - `step16_interpretability_done variables=6 n_lags=25 sample_count=3365`
- 结构校验：
  - `importance.csv`：6 行（变量）；
  - `lag_distribution.csv`：6 行、`lag_0..lag_24` 共 25 列；
  - `lag_distribution` 每行和为 1（可用于直接可视化）。

### Handoff Notes
- Step16 评估导出链路已实现并验收通过；
- 下一步：进入 Step17（鲁棒性实验）前，不再改动 Step16 逻辑。

## 2026-04-28 - Step 17 Completed (Verified)

### Scope
- 执行实施计划 Step17：实现鲁棒性实验脚本，覆盖 clean/noise/spurious 三场景并支持多种子汇总对比。

### What Was Implemented
- 在 `scripts/eval.py` 增加 Step17 CLI 与输出格式：
  - `--step17-robustness`
  - `--robustness-seeds`
  - `--robustness-noise-ratio`
  - `--robustness-noise-std`
  - `--robustness-spurious-ratio`
  - `--robustness-spurious-noise-std`
  - `--robustness-output-prefix`
  - `--robustness-output-dir`
  - `step17_robustness_done`
  - `step17_summary`
  - `step17_delta`
- 在 `src/eval/robustness.py` 实现完整鲁棒实验链路：
  - `parse_seed_arg`：支持逗号/分号分隔种子字符串。
  - `run_robustness_experiment`：按 `seeds` 逐个执行单种子实验并返回汇总。
  - `run_single_seed_robustness`：构建 `clean` / `noise` / `spurious` 三类输入并分别评估。
  - `save_robustness_reports`：将结果与汇总写入 `robustness.json`。
- 场景构造实现细节：
  - `clean`：直接使用 test split 的 `y_hist/x_hist/y_true`。
  - `noise`：按 `noise_ratio` 选取外生变量集合，添加高斯噪声（`noise_std`）。
  - `spurious`：按 `spurious_ratio` 合成外生变量（随机延迟+比例放缩+噪声），并通过 `forecaster` 重建适配新的 `exog_dim`。
- 对齐与兼容性：
  - 支持从 checkpoint 加载 `model_state` 与 `model_config`，必要时宽度不匹配时自动容忍非必须参数，重建 forecaster 输入层以支持 spurious 模式新增变量。
  - 评估指标统一调用 `compute_all`，每个场景输出 `mse/mae/rmse/mape/smape`。

### Verification Status
- 已通过 Step17 验收：`artifacts/robustness.json` 产出 `seed_count=3`，包含 `clean/noise/spurious` 分组及对应
  `noise_vs_clean`、`spurious_vs_clean` 的差值统计（mean/std/min/max）。
- 典型指标已观察到 `noise` 场景相对 clean 有轻微波动，`spurious` 场景显著劣化，证明对比结果可复用且可解释。

### Handoff Notes
- Step17 现已可复用作压测/鲁棒性回归。  
- 下一步建议：Step18（消融实验）在 `scripts/eval.py` 中同样输出多场景多种子 JSON 结构，以便统一评测平台读取。

## 2026-04-28 - Step 18 Completed (Verified)

### Scope
- 执行实施计划 Step18：实现消融实验（`w/o Agent` / `w/o Lag` / `w/o Sparse`）并输出可复现结果。
- 约束：保留与 Step17 一致的 checkpoint 重用策略与多场景汇总方式。

### What Was Done
- 实现并接入 `src/eval/ablation.py`：
  - 新增 `AblationResult` 数据结构，统一记录场景、seed、指标、样本量与来源。
  - 新增 `run_single_seed_ablation` + `run_ablation_experiment`，支持多种子循环、场景开关和配置注入。
  - 实现三类消融变体：
    - `without_agent`：将 `var_weight` 置零并将 `lag_prob` 均匀分配。
    - `without_lag`：强制 `lag_prob[...,0]=1`，固定使用 lag=0。
    - `without_sparse`：将 `var_weight` 全设为 1，移除稀疏正则化约束。
  - 增加 `parse_seed_arg`、`save_ablation_reports`，支持 `ablation.json` 结果持久化。
  - 汇总层 `summarize_ablation` 计算 per-metric 的 mean/std/min/max，并提供 `*_vs_full` 对比增量。
- 实现 `scripts/run_ablation.py` 作为独立入口：
  - 新增 Step18 CLI 参数：`--ablation-seeds`、`--ablation-output-prefix`、`--ablation-output-dir`、`--include-full`、`--force-cpu`、`--no-checkpoint-model-config`。
  - 输出统一日志：
    - `step18_ablation_done`
    - `step18_summary scenario=...`
    - `step18_delta scenario=...`

### Verification Status
- 用户验收通过：`step18` 消融链路可运行，并产出 `artifacts/ablation.json`（当前为单 seed）。
- 当前产物显示：
  - `seed_count=1`
  - 场景完整覆盖：`full` / `without_agent` / `without_lag` / `without_sparse`
  - 对比增量已输出：`without_agent_vs_full`、`without_lag_vs_full`、`without_sparse_vs_full`
- 典型指标汇总见 `artifacts/ablation.json`，文件规模与结构与 Step17 报告风格一致，支持后续多种子扩展。

### Handoff Notes
- Step18 已完成并验收，当前实验层已支持单独执行消融。  
- 下一步建议：与现有 `eval` 管线统一观测入口，可考虑将 `run_ablation.py` 的输出 schema 注册为统一实验仪表盘读取约定（如命名约定、字段版本）。

## 2026-04-28 - Step 19 Post-Verification Follow-up

### Scope
- 进行 step19 之后的上下文延续与文档同步，确保下一位开发者可直接接续。

### What Was Done
- 按仓库约束完整阅读 `memory-bank/architecture.md` 与 `memory-bank/design-document.md`。
- 核对 `src/agent/llm_policy.py` 与 Step19 实现一致性：当前为纯本地确定性 mock，不依赖外部 LLM API。
- 在 `progress.md` 追加 Step19 后续同步说明，保留可追溯执行轨迹（Context reset 场景）：
  - step19 已通过 `--step19-dry-run` 的双向配置路径验证；
  - 决策优先级为 CLI 覆盖优先、再模型配置项、再历史 `policy_type` 兜底。
- 在 `architecture.md` 追加 Step19 架构洞察，更新当前阶段描述与策略切换设计认知，便于下一步 Step20 集成真实 API。

### Handoff Notes
- 后续步骤建议从 Step20（真实 LLM 客户端接入）起，优先复用已有的统一策略解析入口，最小化策略切换面改动。

## 2026-04-28 - Step 19 Completed (Verified)

### Scope
- 执行实施计划 Step19：实现 LLMPolicy 占位联调（mock）并支持配置驱动切换，不进入训练主路径。

### What Was Implemented
- 在模型配置中加入 LLM mock 开关与参数：
  - `configs/model/patchtst.yaml`
    - `policy_type: differentiable`
    - `use_llm_policy: false`
    - `policy_temperature: 1.0`
- 在 `scripts/train.py` 增加 Step19 smoke：
  - 新增 `--step19-dry-run`
  - 新增统一策略解析函数 `_resolve_policy_settings`（CLI 覆盖 > `use_llm_policy` > `policy_type/policy_temperature`）
  - `step19_smoke` 打印实际策略类型与类名、`y_pred` 形状。
- 将策略解析与策略实例化在关键入口统一落地：
  - `scripts/train.py` 中 Step7/9/11/训练路径都使用解析后的策略配置；
  - `scripts/eval.py`、`scripts/run_ablation.py` 也接入同一解析逻辑并保持 CLI 覆盖能力。

### Verification Status
- 你刚才执行的两条命令已通过：
  - `python scripts/train.py --step19-dry-run --set model.use_llm_policy=true`
  - `python scripts/train.py --set model.use_llm_policy=false --policy-type llm --step19-dry-run`
- 两次都输出 `step19_smoke resolved_policy_type=llm` 且 `policy_class=LLMPolicy`，`y_pred_shape=(1, 24)`，前向链路无误。

### Handoff Notes
- Step19 已完成并通过验证；
- 真实 API 接入（当前未启用）建议在 Step20 作为单独后续工作处理，保持 v1 主链路默认走可复现 mock 逻辑。

## 2026-04-28 - Step 20 Completed (Regression Suite Verified)

### Scope
- 执行 Step20 集成回归验收脚本（训练 + 评估 + 可解释性 + 鲁棒性 + 消融）。
- 明确约束：保留现有架构边界（PatchTST / Differentiable Agent 路径为默认主链路），通过现有回归脚本统一检查关键交付。

### What Was Done
- 新增并使用 `scripts/step20_regression.py` 进行一次端到端回归：
  - 训练阶段：`artifacts/checkpoints/step20/best.pt`
  - 评估阶段：`artifacts/metrics.json`、`artifacts/metrics.csv`
  - 可解释性阶段：`artifacts/importance.csv`、`artifacts/lag_distribution.csv`
  - 鲁棒性阶段：`artifacts/robustness.json`
  - 消融阶段：`artifacts/ablation.json`
- 结合 `scripts/step20_regression.py` 的验收报告文件：
  - `artifacts/step20_report.json` 记录 `step=20` 与 `status=passed`。
  - 报告内检查项 `training / metrics_complete / interpretability / robustness / ablation / overall` 全部 `passed=true`。
- 复用 `Step19` 的策略解析机制（`policy_type` 与 `policy_temperature`）：
  - 保持 `differentiable` 为主链路；
  - 回归脚本输出包含 `backbones=['patchtst']`，确认 backbone 注册可发现且可运行。

### Verification Status
- 用户确认 Step20 回归通过，`artifacts/step20_report.json` 中 `status="passed"`。
- 验收项覆盖完整：训练、测试指标、解释性导出、鲁棒性对比、消融实验均有对应产物且有“passed”标志。
- 该记录用于后续开发者在无上下文重建时快速判断当前交付线可复现。

### Handoff Notes
- Step20 标志着全链路回归验收完成（至少到单种子层级），可进入“发布准备/多Backbone可扩展性”阶段工作。
---
