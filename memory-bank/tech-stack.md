# ExoAgent 技术栈推荐（简单但健壮）

## 1. 设计原则

- 简单：优先少依赖、少框架嵌套、学习成本低
- 健壮：可复现、可监控、可恢复（checkpoint）
- 可扩展：v1 先 PatchTST，后续可平滑接入多 Backbone 与 LLM Policy

---

## 2. 核心技术栈（推荐）

### 2.1 语言与运行环境

- `Python 3.11`  
  - 生态成熟、兼容 PyTorch 与主流科学计算库

### 2.2 深度学习框架

- `PyTorch 2.3+`（CUDA 版本按本机驱动匹配）  
  - 主训练框架，满足 Agent + Forecaster 的模块化实现
- `torchvision`（可选）  
  - 本项目可不必依赖，除非后续需要额外工具函数

### 2.3 数值与数据处理

- `numpy`：底层数值计算
- `pandas`：时序数据清洗、对齐、缺失处理
- `scikit-learn`：标准化、基础指标/工具函数

### 2.4 配置与实验管理

- `PyYAML`：配置文件解析（`yaml`）
- `OmegaConf`：层级配置与覆盖（CLI 友好）

说明：  
不强制引入 Hydra，保持配置系统轻量；当实验规模扩大再升级。

### 2.5 日志与可观测性

- `TensorBoard`：训练曲线与指标可视化
- `loguru`（或 Python `logging`）：结构化日志

### 2.6 指标与可解释性输出

- `numpy/pandas`：导出 `importance.csv` 与 `lag_distribution.csv`
- `matplotlib` + `seaborn`（可选）：生成 bar/heatmap 图

### 2.7 工程质量与测试

- `pytest`：单元测试与回归测试
- `ruff`：lint + import 排序（替代多工具组合，简单高效）
- `black`：代码格式化（稳定统一）

### 2.8 命令行与脚本

- `typer`（推荐）或 `argparse`（零依赖）

---

## 3. 目录与模块对应关系

- `src/data`：pandas + sklearn
- `src/stats`：numpy / torch 统计计算
- `src/agent`：PyTorch（DifferentiablePolicy，预留 LLMPolicy）
- `src/reconstruction`：torch 张量变换
- `src/forecaster`：PatchTST Adapter + registry
- `src/train`：优化器、损失、指标、早停、checkpoint
- `src/eval`：benchmark / robustness / ablation

---

## 4. LLM API 预留栈（v1 不强依赖）

当前阶段只预留接口，不进入主训练链路。  
后续若接入大模型 API，建议：

- `openai`（官方 SDK）
- `tenacity`（重试）
- 本地缓存：`sqlite3`（标准库）或 `diskcache`（可选）

---

## 5. RTX 4050 单卡建议

- 开启混合精度：`torch.cuda.amp` 或 `torch.autocast`
- 启用 `cudnn.benchmark = True`
- 默认 batch size 从 `16/32` 起步，按显存上调
- OOM 时优先降 `batch_size`，其次降 `input_len`

结论：该技术栈可在 RTX 4050 上稳定支撑 v1 训练与实验。

---

## 6. 版本基线（建议）

```txt
python==3.11
torch>=2.3
numpy>=1.26
pandas>=2.2
scikit-learn>=1.4
pyyaml>=6.0
omegaconf>=2.3
tensorboard>=2.16
loguru>=0.7
matplotlib>=3.8
seaborn>=0.13
pytest>=8.0
ruff>=0.5
black>=24.0
typer>=0.12
```

---

## 7. 最小安装集（先跑通）

若你想先尽快开工，先装这组最小依赖即可：

```txt
python==3.11
torch>=2.3
numpy>=1.26
pandas>=2.2
scikit-learn>=1.4
pyyaml>=6.0
omegaconf>=2.3
tensorboard>=2.16
```

其余工具（pytest/ruff/black/可视化）可在 Phase 2 再补齐。

