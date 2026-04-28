# Architecture Notes

## Current Phase
- Current phase: Step 20 regression pass completed (end-to-end pipeline validated). Next: Step21 (release hardening / real LLM backend rollout strategy).
## Top-Level Structure

### `configs/`
- 浣滅敤锛氱粺涓€閰嶇疆鏉ユ簮锛屾敮鎸佲€滈粯璁ゅ叆鍙?+ 鍒嗙粍鏂囦欢 + CLI 瑕嗙洊鈥濄€?- 鏂囦欢璇存槑锛?  - `configs/default.yaml`锛氶厤缃叆鍙ｏ紝澹版槑 `defaults` 閫夋嫨鍒嗙粍閰嶇疆銆?  - `configs/model/patchtst.yaml`锛氭ā鍨嬪弬鏁帮紙backbone銆乮nput_len銆乸red_len銆乵ax_lag_k 绛夛級銆?  - `configs/data/etth1.yaml`锛氭暟鎹弬鏁帮紙鏁版嵁璺緞銆佸垪鍚嶃€佸垏鍒嗘瘮渚嬶級銆?  - `configs/train/default.yaml`锛氳缁冨弬鏁帮紙batch銆乴r銆乪arly stop銆乤mp 绛夛級銆?  - `configs/exp/default.yaml`锛氬疄楠屽弬鏁帮紙seed銆乲_search銆佸紑鍙?楠屾敹绉嶅瓙鏁伴噺锛夈€?
### `data/`
- 浣滅敤锛氭湰鍦版暟鎹牴鐩綍銆?- 褰撳墠绾﹀畾锛欵TTh1 璺緞涓?`data/raw/ETTh1/ETTh1.csv`锛堢敱鐢ㄦ埛鎻愪緵鏁版嵁鏂囦欢锛夈€?
### `src/`
- 浣滅敤锛氫笟鍔″疄鐜颁富鐩綍锛屾寜妯″潡鑱岃矗鎷嗗垎銆?
### `scripts/`
- 浣滅敤锛欳LI 鍏ュ彛鑴氭湰鐩綍銆?
## `src/` File Roles

### `src/utils/config.py`锛圫tep 2 鏍稿績锛?- 浣滅敤锛氶厤缃郴缁熶腑鏋€?- 璐熻矗锛?  - 鍔犺浇 `configs/default.yaml`銆?  - 鎸?`defaults` 鍚堝苟 `model/data/train/exp` 鍒嗙粍閰嶇疆銆?  - 鎺ユ敹 dotlist 瑕嗙洊锛堜緥濡?`train.batch_size=16`锛夈€?  - 杈撳嚭鏈€缁堣В鏋愰厤缃紙YAML锛夈€?
### `src/utils/seed.py`锛圫tep 3 鏂板锛?- 浣滅敤锛氬鐜版€т笌璁惧绛栫暐鍏ュ彛銆?- 璐熻矗锛?  - 缁熶竴璁剧疆 Python / NumPy / Torch 闅忔満绉嶅瓙銆?  - 鎺у埗 cudnn 鐨?deterministic / benchmark 琛屼负銆?  - 鑷姩閫夋嫨杩愯璁惧锛堜紭鍏?CUDA锛夈€?  - 缁熶竴鍒ゅ畾 AMP 鏄惁鍚敤銆?
### `src/utils/logger.py`锛圫tep 3 鏂板锛?- 浣滅敤锛氳繍琛屾棩蹇楀熀纭€璁炬柦銆?- 璐熻矗锛?  - 鍒濆鍖栨帶鍒跺彴鏃ュ織鍜屾枃浠舵棩蹇椼€?  - 鑷姩鍒涘缓杈撳嚭鐩綍銆?  - 閬垮厤閲嶅鍒濆鍖栧鑷撮噸澶?handler銆?
### `src/data/`
- `datamodule.py`锛欴ataModule 涓讳綋锛圫tep 4 瀹炵幇锛夈€?  - 鏀寔 `from_dict` 鏂瑰紡鍒涘缓銆佹暟鎹姞杞姐€佹椂闂村榻愶紙鍚噸澶嶆椂闂村幓閲嶏級銆佺己澶卞～琛ャ€佷互鍙婂鐞嗘憳瑕佽緭鍑恒€?- `transforms.py`锛氭暟鎹澶勭悊宸ュ叿鍑芥暟锛圫tep 4 瀹炵幇锛夈€?  - 鏀寔鏃堕棿鍒楄В鏋愩€佹椂闂寸储寮曡ˉ榻愩€佹暟鍊煎垪杞寲銆佺己澶卞€兼寜 `ffill_bfill + fallback` 琛ラ綈銆?
### `src/stats/`
- `correlation.py`锛氱粺璁＄壒寰佽绠楋紙Pearson 涓?lag-correlation锛孲tep 6锛夈€?
### `src/agent/`
- `policy_base.py`锛氱瓥鐣ユ娊璞″熀绫伙紙Step 7锛夈€?- `differentiable_policy.py`锛歷1 涓荤瓥鐣ワ紙Step 8锛夈€?- `llm_policy.py`锛歀LM 绛栫暐鍗犱綅锛圫tep 19 鑱旇皟锛夈€?
### `src/reconstruction/`
- `lag_reconstruct.py`锛氭寜 `var_weight` 涓?`lag_prob` 閲嶆瀯 `z_exog`锛圫tep 9锛夈€?
### `src/forecaster/`
- `base.py`锛欶orecaster 缁熶竴鎺ュ彛锛圫tep 10锛夈€?- `patchtst_adapter.py`锛歅atchTST 閫傞厤瀹炵幇锛圫tep 10锛夈€?- `registry.py`锛歜ackbone 娉ㄥ唽鏈哄埗锛圫tep 10锛夈€?
### `src/model/`
- `exoagent_model.py`锛氱鍒扮缁勮鍏ュ彛锛圫tep 11锛夈€?
### `src/train/`
- `trainer.py`锛氳缁?楠岃瘉/鏃╁仠/checkpoint锛圫tep 13锛夈€?- `losses.py`锛氭崯澶卞嚱鏁帮紙Step 12锛夈€?- `metrics.py`锛氭寚鏍囪绠楋紙Step 12锛夈€?
### `src/eval/`
- `evaluate.py` (Step 15 + Step16 interpretability export), `robustness.py` (Step17), `ablation.py` (Step18).
### `src/utils/io.py`
- 浣滅敤锛氶€氱敤 I/O 宸ュ叿锛堝悗缁€愭琛ュ厖锛夈€?
## `scripts/` File Roles
- `scripts/train.py`锛氬綋鍓嶇敤浜?Step 2 + Step 3 鑱斿悎楠岃瘉锛涘悗缁墿灞曚负姝ｅ紡璁粌鍏ュ彛銆?- `scripts/eval.py`锛氳瘎浼板叆鍙ｏ紙寰呭疄鐜伴€昏緫锛夈€?- `scripts/run_ablation.py`锛氭秷铻嶅叆鍙ｏ紙寰呭疄鐜伴€昏緫锛夈€?
## Design Insights

### After Step 2
- 閰嶇疆绯荤粺褰㈡垚绋冲畾鍒嗗眰锛歚鍏ュ彛 defaults` -> `鍒嗙粍閰嶇疆` -> `CLI 瑕嗙洊`銆?- 璁粌閫昏緫鍙彧璇诲彇閰嶇疆锛屼笉闇€瑕佸叧蹇冮厤缃潵婧愩€?
### After Step 3
- 褰㈡垚鈥滈厤缃眰 -> 杩愯鍒濆鍖栧眰 -> 涓氬姟灞傗€濆垎灞傦細
  1. 閰嶇疆灞傦細鎻愪緵鍙傛暟涓庣瓥鐣ユ潵婧愩€?  2. 杩愯鍒濆鍖栧眰锛氳礋璐ｅ彲澶嶇幇涓庣幆澧冭惤鍦般€?  3. 涓氬姟灞傦細鍚庣画 Data/Model/Train/Eval 浠呮秷璐圭ǔ瀹氫笂涓嬫枃銆?- 杩欒兘鏄捐憲鍑忓皯鍚庣画姝ラ涓殑闅愬紡鐘舵€侀棶棰樺苟鎻愬崌璺ㄨ剼鏈竴鑷存€с€?

## Step5 Hotfix
- 2026-04-27: Fixed DataModule.from_dict ratio parsing for step5 dry-run when train_ratio/val_ratio/test_ratio are OmegaConf AnyNode-like values; added robust numeric coercion before float conversion.

## Step5 Completed
- 2026-04-27：Step 5 dry-run 验证通过（`--step5-dry-run --input-len 96 --pred-len 24 --batch-size 32`）。
- 成功输出 `step5_split` 与 `step5_train_batch0_shapes`，说明切分与滑窗链路与 dataloader 可用。
- 同时保持 AnyNode 配置兼容修复，避免 `train_ratio`/`val_ratio`/`test_ratio` 转 float 失败。

## Step6 Completed
- 2026-04-28：Step 6 statistics module 验证通过。
- 完成 src/stats/correlation.py，实现 compute_stats（Pearson + lag0..K）与 compute_stats_array，输出 stats:[B, N, K+2]。
- 新增 scripts/train.py --step6-dry-run，基于 cfg.model.max_lag_k 可输出 step6_split=... stats_shape=(B, N, K+2)。
- 用户侧验证结果显示：model.max_lag_k=24 输出 (..., 6, 26)，model.max_lag_k=12 输出 (..., 14)，与 K+2 期望一致。
- 下一步目标：Step 7（AgentPolicy 抽象层）。

### After Step 7
- 2026-04-28：完成 AgentPolicy 抽象层，统一了策略接口与输入输出约定。
- `AgentPolicyBase` 作为统一入口，规范 `stats -> (var_weight, lag_prob)` 的 shape 与归一化要求。
- `DifferentiablePolicy` 与 `LLMPolicy(mock)` 通过 Step7 smoke 命令可互换调用，满足策略切换场景。

### After Step 8
- 完成 Differentiable Policy 主体（Step8）实现：
  - `DifferentiablePolicy` 使用共享编码器 + `var_head(sigmoid)` + `lag_head(softmax)`；
  - `stats [B, N, K+2]` 映射到 `var_weight [B, N]`、`lag_prob [B, N, K+1]`；
  - 接口层加入有限值与 `var_weight` 区间防护，提高 Step8 smoke 的稳健性。
- `scripts/train.py --step8-dry-run` 已接入，用于快速随机前向验证；
- 当前路径可作为 `Step11` 前向组装时的策略主体实现基线。

### After Step 9
- 完成 Feature Reconstruction（重构）实现：
  - 新增 `src/reconstruction/lag_reconstruct.py`，核心接口 `reconstruct_exogenous(x_hist, var_weight, lag_prob) -> z_exog`；
  - `x_hist [B, T, N]`、`var_weight [B, N]`、`lag_prob [B, N, K+1]` 映射为 `z_exog [B, T, N]`；
  - 先按 `lag` 构造候选再按 `lag_prob` 聚合，最后按 `var_weight` 做变量级过滤。
- Step9 链路已接入 `scripts/train.py --step9-dry-run`：
  - 人工样本手算对齐（`max_abs_err=0.00000000`）；
  - 与真实 train split 的 stats -> policy -> reconstruct 全链路可执行；
  - 该步骤输出形状与 Step8/Step6 约定一致（`stats`、`var_weight`、`lag_prob` 与 `z_exog`）。

### After Step 10
- 完成 Forecaster 接口与 PatchTST 适配层：
  - 新增 `src/forecaster/base.py`：统一 `ForecasterBase` 输入输出约定（`forward(y_hist, z_exog) -> y_pred`）。
  - 新增 `src/forecaster/patchtst_adapter.py`：提供 `PatchTSTForecaster` 的最小可运行适配实现。
  - 新增 `src/forecaster/registry.py`：实现 backbone 注册、查询与按名创建能力。
- Step10 已接入 `scripts/train.py --step10-dry-run`：
  - 验证 `patchtst` 可在注册表枚举与实例化；
  - 手工样本输出形状为 `y_pred [1, pred_len]`；
  - `train` split 全链路输出 `y_pred_shape=(B, H)` 与 `y_true_shape=(B, H)` 对齐。

### After Step 11
- 完成 ExoAgentModel 端到端前向装配：
  - 新增 `src/model/exoagent_model.py`：
    - 统一接收 `y_hist [B, T]` 与 `x_hist [B, T, N]`；
    - 进行 Step6-9 风格统计/策略/重构/预测全链路调用。
  - 支持策略切换：
    - `differentiable`：`DifferentiablePolicy`
    - `llm`：`LLMPolicy`（v1 mock）
  - 支持 Forecaster 动态创建（registry + `model.backbone`）。
- `scripts/train.py --step11-dry-run` 通过形状冒烟：
  - `y_pred_shape=(12171, 8)`，`stats_shape=(12171, 6, 6)`，`lag_prob_shape=(12171, 6, 5)`，`z_exog_shape=(12171, 16, 6)`。
  - 成功形成 Step11 的最小可运行端到端闭环，可直接承接 Step12 损失与评估实现。

### After Step 12
- 完成损失与指标模块（Step12）：
  - `losses.py`：实现 `compute_loss` 与 `ExoAgentLoss`，含 `MSE + L1 + 熵` 组合与 `pred/l1/entropy/total` 分项输出；
  - `metrics.py`：实现 `compute_all`（MSE/MAE/RMSE/MAPE/sMAPE）；
  - `scripts/train.py`：Step12 dry-run 支持 `--step12-disable-pred/use_pred/use_l1/use_entropy` 配置与 CLI 覆盖；
  - `configs/train/default.yaml`：加入 Step12 默认开关 `use_pred`、`use_l1`、`use_entropy`（默认 `true`）。
- 验证结论：在本地 `--step12-dry-run` 中，指标与 `loss` 均与手算一致且稳定。

### After Step 13
- 完成训练主流程落地（`src/train/trainer.py`）：
  - 支持 train/val 批次循环、每 epoch 指标汇总与反向更新；
  - 集成 `ExoAgentLoss` 与 `compute_all`；
  - 基于 `val_MAE` 的 early stop 策略；
  - `best.pt` checkpoint 持久化与回放。
- Step13 CLI 集成（`scripts/train.py`）：
  - 新增 `--step13-train`、`--step13-epochs`、`--step13-checkpoint-dir`；
  - 训练结果输出含 `step13_train_done` 摘要。
- 模型训练中间量支持：
  - `src/model/exoagent_model.py` 新增 `forward_with_intermediates`，返回 `y_pred` 与中间输出 `var_weight`、`lag_prob`，供训练和可解释统计使用。

### After Step 14
- 完成训练显存与稳定性优化（`scripts/train.py` + `src/train/trainer.py`）：
  - 接入 AMP 训练路径：
    - `ExoAgentTrainer` 增加 `use_amp` 配置；
    - 训练前向使用 `autocast`；
    - 损失反向改为 `GradScaler` 缩放。
  - 保留并复用梯度裁剪策略：`trainer.criterion` 后在 `unscale_` 与 `clip_grad_norm_` 结合下生效。
  - 增加 Step14 运行入口 `--step14-train`；
  - 增加 OOM 降级策略：`batch_size` 失败后按半减重试，避免单次配置导致全局阻塞。
- 验证结论：
  - 在本地已跑通 `step14_train_done`，包含 `checkpoint`、`best_val_mae`、`batch_size=32`、`amp_enabled=False` 的完整训练汇总；未触发 OOM 重试。
- 后续建议：
  - 在下一步可继续将 `torch.cuda.amp` 的 API 迁移到 `torch.amp`，消除 PyTorch FutureWarning。
### After Step 15
- 完成测试集评估链路（`scripts/eval.py` + `src/eval/evaluate.py`）：
  - 统一输出 `step15_eval_done`。
  - 评估产物固定导出 `metrics.json` 与 `metrics.csv` 到 `artifacts/`。
  - `metrics` 包含 `MSE/MAE/RMSE/MAPE/sMAPE` 五项。
- `trainer` 与 `evaluate` 的检查点协同机制落地：
  - `src/train/trainer.py` 在保存 checkpoint 时附带 `model_config`（模型结构元数据）。
  - `src/eval/evaluate.py` 加载 checkpoint 时优先按元数据恢复模型参数形状，减少结构不匹配导致的加载失败。
- `src/utils/io.py` 新增通用 I/O 工具方法（`ensure_dir`, `dump_json`, `dump_metrics_csv`），用于 Step15 与后续报告类产物统一输出。
### After Step 16
- Step16 (Interpretability export) has been implemented and validated:
  - `scripts/eval.py` adds `--step16-interpretability` and `--interpretability-output-prefix`, and prints `step16_interpretability_done`.
  - `src/eval/evaluate.py` adds `InterpretabilityOutput` + `evaluate_test_set(..., export_interpretability)` to export global variable importance and lag distribution.
  - `src/utils/io.py` adds `dump_importance_csv` and `dump_lag_distribution_csv`.
  - Output artifacts: `artifacts/importance.csv` (columns: `variable,importance`) and `artifacts/lag_distribution.csv` (`variable,lag_0..lag_K`).
  - `lag_distribution` rows are row-normalized before save.

### After Step 17
- Step17 (Robustness experiments) has been implemented and validated:
  - `scripts/eval.py` adds `--step17-robustness` and a set of robustness hyper-parameters (`ratio` / `std`) args; summary logs include:
    - `step17_robustness_done`
    - `step17_summary scenario=...`
    - `step17_delta scenario=...`
  - `src/eval/robustness.py` defines the three scenarios as a reusable experimental protocol:
    - `clean`: evaluate on original `test` windows as baseline.
    - `noise`: inject Gaussian noise to a `noise_ratio` subset of exogenous channels.
    - `spurious`: append synthetic exogenous channels built from shifted noisy source channels and auto-rebuild forecaster input projection for expanded `exog_dim`.
  - Checkpoint policy is explicit:
    - supports default config inference and `--no-checkpoint-model-config`;
    - loads `model_config` from checkpoint when available for exact shape reconstruction.
  - Reporting is consolidated:
    - per-seed results with per-metric values are serialized to `artifacts/robustness.json`;
    - seeds are aggregated into mean/std/min/max, with extra `noise_vs_clean` and `spurious_vs_clean` delta blocks for decision-ready comparison.
  - Architectural insight added:
    - Step17 confirms robustness is best treated as part of evaluation layer (`src/eval/*`) rather than training loop, with deterministic window reuse and metric-only perturbation branches to isolate perturbation sensitivity.

### After Step 18
- Step18 (Ablation experiments) has been implemented and validated:
  - Core ablation machinery is in `src/eval/ablation.py`:
    - `AblationResult` 统一输出结构。
    - `run_single_seed_ablation` / `run_ablation_experiment` 组织多种子场景执行。
    - `summarize_ablation` 统一输出 mean/std/min/max，并在 `full` 已包含时生成 `*_vs_full` 对比块。
  - `scripts/run_ablation.py` 是 step18 的独立入口：
    - 支持 `--ablation-seeds`、输出目录/前缀、`--include-full`、`--force-cpu`、`--no-checkpoint-model-config`。
    - 打印 `step18_ablation_done`、`step18_summary`、`step18_delta`。
  - 结果落盘策略与 Step17 对齐：`ablation.json`。
- Architectural insight added:
  - Step18 进一步印证了“实验型任务作为 `src/eval/*` 的同构模式（场景变换 + 统一评估 + JSON 汇总）”是可扩展的，新增实验只需补充场景构造与报告字段，无需改动训练主链路。

### After Step 19
- Step19 在配置与命令端形成统一策略解析入口，并将 LLM mock 联调从 `Step` 入口解耦到通用解析函数，降低后续接入真实 API 的成本：
  - 在脚本侧抽象 `resolve_policy_settings`：统一解析优先级为 CLI 覆盖 > 模型 `use_llm_policy` > 历史 `policy_type`；
  - `ExoAgentModel` 与 `scripts/train.py`/`scripts/eval.py`/`scripts/run_ablation.py` 的策略实例化路径复用同一套解析逻辑；
  - `llm` 路径在 Step19 仅走 mock（`src/agent/llm_policy.py`），保持前向闭环可控可复现，输出 `y_pred_shape=(B, H)`。
- 当前架构建议：将真实 LLM 客户端接入放在 Step20，沿用已验证的策略解析/实例化骨架，在策略层内新增 adapter，避免重构现有训练与评估入口。

### After Step 20
- Step20 回归脚本 (`scripts/step20_regression.py`) 建立了**统一发布验收入口**，将训练、评估、解释性、鲁棒性与消融串成一次可执行链路：
  - 统一配置与运行时摘要（device/seed/overrides）写入 `artifacts/step20_report.json`；
  - 每个阶段独立 `passed` 检查点与 `artifact` 路径（`metrics`、`robustness`、`ablation`、解释文件）可追踪；
  - 实验性工作从散落脚本集中到 `step20` 报告聚合，便于回归比对与 CI 化。
- 架构上的关键结论是：`src/train/*` 与 `src/eval/*` 已可共享同一检查点/模型配置读取与输出约定；
  通过 `script` 层封装实现“单入口回归验证”即可覆盖全链路质量，而无需改动核心模块。
- 当前状态判定：主链路架构（数据 -> stats -> 策略 -> 重构 -> 预报 -> 指标/实验）在单种子条件下已可稳定完成闭环验收；剩余主要风险集中在下一步真实 LLM 客户端接入与更完整的多种子稳定性复现验证。

