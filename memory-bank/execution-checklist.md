# ExoAgent 后续执行清单（Step20 之后）

## 1. 执行规则

1. 每个 Step 聚焦单一目标，完成后必须先通过验证再进入下一步。  
2. 所有功能变更需同步到 `memory-bank/progress.md` 与 `memory-bank/architecture.md`。  
3. 任何实验性变更优先保证最小变更面，避免改动已验证的 Step1~20 核心链路。  
4. 每个 Step 输出必须有可复现证据（日志、report、产物文件或关键指标快照）。  

---

## 2. Step21（AI-Dev-2）：真实 LLM 客户端接入

### Scope
- 在 `LLMPolicy` 中接入可切换真实 LLM backend（优先保留 mock 作为回退路径）。
- 保证与现有策略解析优先级兼容：CLI 覆盖 > `use_llm_policy` > `policy_type`。

### What to implement
- 在 `src/agent/llm_policy.py` 新增 adapter 入口，例如 `LLMClient` 接口与 `OpenAIAdapter`（默认按配置可关闭）。
- 引入输出解析策略：
  - 从 LLM 响应中抽取 `var_weight`（长度 N）与 `lag_prob`（长度 K+1）；
  - 解析失败时降级到可复现的 mock 路径；
  - 保持输出形状与有效性校验（`var_weight∈[0,1]`, `lag_prob` 行和为 1）。
- 补充配置项（`configs/model/patchtst.yaml`）：
  - `llm_client.provider/model/api_key/base_url/temp/top_p/max_tokens/request_timeout/retry` 等；
  - 开关：`enable_fallback_to_mock`（默认 `true`）。
- 运行时安全：
  - 为网络/超时/限流增加重试与异常分类；
- 回归验证：
  - `--step19-dry-run` 与 `--step20` 下都可在 `llm` 路径切换时稳定运行。

### Verification
- 验证命令建议：
  - `python scripts/train.py --step19-dry-run --policy-type llm --set model.use_llm_policy=true`
  - `python scripts/train.py --step20-regression --set model.policy_type=llm --set model.use_llm_policy=true`
- 对照项：
  - 与 mock 差异仅在策略来源；
  - 回退机制在解析异常时生效且不阻塞训练。

### Acceptance
- Step21 通过且不引入主链路回归失败；
- 无可复现随机性破坏，Step20 可验证产物在 mock 与默认路径保持可回放。

---

## 3. Step22（AI-Dev-1）：多种子稳定性与 Step20 回归增强

### Scope
- 将 Step20 回归从单种子提升到三种子，形成更稳健的发布门禁。

### What to implement
- 对 `scripts/step20_regression.py` 增加参数化种子列表默认行为（建议 3 种子）。
- 输出 `step20_report.json` 中新增：
  - `multi_seed` 标记；
  - `mean/std/min/max` 汇总；
  - 跨种子异常样本可回放信息。
- 在 `artifacts/step20_report.json` 中补充比较字段：
  - `checks.metrics_complete.std_by_metric`
  - `checks.robustness.noise_vs_clean.std`
  - `checks.ablation.full_vs_without_sparse.std`。
- 固定随机/数据切片策略：
  - 确保 seed 只影响模型与训练过程；
  - 数据路径与配置固定避免外部漂移。

### Verification
- 在 `train.epochs` 下至少跑 3 个种子；
- 校验关键指标（MAE/MSE）波动率满足验收阈值（建议 `<= 1.5%`，按配置文档约定）。

### Acceptance
- 多种子回归通过；
- Step20 报告清晰体现跨种子可复现性与波动范围。

---

## 4. Step23（AI-Dev-3）：发布硬化与可观测性

### Scope
- 完成发布前最终清单：文档、CLI 默认输出、回归可执行性、脚本可运行性。

### What to implement
- 标准化可执行流程文档：
  - 新增 `README` 快速启动段（若不存在则创建）；
  - 明确 `step20_regression` 一条龙命令与产物路径；
- 统一告警与报告字段版本：
- 锁定 `artifacts` 命名与 schema（`metrics`, `importance`, `lag_distribution`, `robustness`, `ablation`, `step20_report`）。
- CI 可选项（本地替代可行）：
  - 提供一键脚本；  
  - 运行 `step12`/`step15`/`step20` 的最小 smoke。
- 风险项归档到 `progress.md` 与 `architecture.md` 的下一次更新。

### Verification
- 按单条流程从 `data -> train -> eval -> interpretability -> robustness -> ablation` 连跑；
- 产物完整且字段可解析（JSON 可反序列化，无缺失字段）。

### Acceptance
- 新人可按文档从零复现一次完整 pass；
- 无需手工补丁即可重放 Step20 报告。

---

## 5. 维护与验收门禁（所有 Step 共用）

1. 任何代码改动前后必须记录 `memory-bank/progress.md`（append-only）。  
2. Step21/22/23 输出必须有对应 JSON/CSV 产物或日志证据。  
3. 回归脚本失败优先修复，严禁跳过验证继续推进。  
4. 如涉及架构边界变更，必须更新 `memory-bank/architecture.md` 的 `Current Phase` 与 `Design Insights`。  

