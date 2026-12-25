# Economist Curator

> **在线榜单演示：** [https://longxylab.github.io/economist-picks/](https://longxylab.github.io/economist-picks/)

自动解析每周《经济学人》（*The Economist*）原刊 PDF，通过**两阶段混合评审漏斗**严格筛选 **≥ 9.0 / 10** 的必读佳作，无损导出对应原刊 PDF 页面并生成可搜索、可排序的单文件静态阅读榜单 `index.html`。

## 核心架构

```text
原刊 PDF（只读）
  └─▶ PyMuPDF 解析与切分（目录解析 / 真实主标题提取 / 广告与商业增刊自动剔除）
        └─▶ Stage 1 初筛：纯文本高召回过滤（gpt-6-luna，默认 cutoff 8.0 / 上限 35%）
              └─▶ Stage 2 终审：多模态严格打分（claude-sonnet-5-6，158-DPI 原刊页面图 + 正文）
                    └─▶ 四维 10 分制 + 3 项硬门槛校验 ──▶ 全量归档 JSON + 导出必读 PDF + index.html
```

- **两阶段混合漏斗（单期成本约 `$0.3`）**
  - **Stage 1（高召回初筛）**：基于提取正文快速过滤常规周刊报道，防止普通好文扎堆送审，同时避免误杀深度调查、数据拆解与长文。
  - **Stage 2（严格多模态终审）**：将文章完整原刊页面渲染为 **158-DPI JPEG** 连同正文一起送审，确保图表、地图与 *Graphic detail* 一并纳入评估；按 **信息增量（3.0）+ 证据与论证（3.0）+ 长期价值（2.0）+ 阅读回报（2.0）**（`0.5` 步长）打分，并严格校验 3 项缺一不可的硬门槛（总分 `≥ 9.0`、存在不可替代的长处、全文值得通读）。
  - **高稳健与断点续跑**：内置文章级原子 Checkpoint（中断后自动续跑，不重复计费）、已完成期号 SHA-256 自动跳过，以及本地 JSON 引号容错修复层。
- **零成本本地 `rebuild`（0 次 LLM API 调用）**
  - 每期所有文章（含初筛淘汰和 `< 9.0` 落选篇）的细分得分、长处与短板均完整保存在 `data/issues/YYYY-MM-DD.json`。
  - 后续调整入选阈值（如降到 `8.5` 或升到 `9.5`）、重新筛选候选、增删导出 PDF 或更新 `index.html` 模板时，直接运行 `rebuild` 即可在本地秒级重建，**零 API 费用**。
- **双通道随时切换**
  - 默认支持 **AiHubMix** 与 **OpenRouter** 两条实时 OpenAI 兼容通道（通过 `.env` 中的 `API_PROVIDER` 随时切换），并保留 **Google Gemini** 可选后端。

## 安装与配置

### 1. 环境准备

需要 Python 3.12+ 和 [uv](https://docs.astral.sh/uv/)：

```bash
git clone https://github.com/longxylab/economist-curator.git
cd economist-curator
uv sync
```

### 2. 初始化配置与密钥

```bash
cp config.example.toml config.toml
cp .env.example .env
```

- 编辑 `config.toml`：设置 `inbox_dir`（原刊 PDF 文件夹，程序只读不改）和 `output_dir`（输出目录），按需调整阈值或并发数。
- 编辑 `.env`：选择通道并填入 API Key（**切勿将密钥写入 `config.toml`**）：

```dotenv
API_PROVIDER=aihubmix          # 可选 "aihubmix" 或 "openrouter"
AIHUBMIX_API_KEY=your_key_here
OPENROUTER_API_KEY=your_key_here
```

## 运行步骤

```bash
# 1. 0 API 成本试跑：验证原刊目录解析、标题提取与广告/商业增刊过滤
uv run economist-curator run --dry-run

# 2. 运行完整两阶段评审（自动跳过已完成期号，支持 Ctrl+C 后断点续跑）
uv run economist-curator run
# 或仅处理单期 PDF：
uv run economist-curator run /path/to/The_Economist_YYYY-MM-DD.pdf

# 3. 零成本本地重建：调整门槛并同步更新导出 PDF 与 index.html（0 API 调用）
uv run economist-curator rebuild --threshold 8.5 --prune-unselected

# 4. 检查单期切分结果或历史评分明细（含 8.0–8.5 遗珠）
uv run economist-curator inspect 2026-11-14

# 5. 查看收件箱处理进度、入选篇数与累计 Token 消耗
uv run economist-curator status
```

## 输出目录结构

```text
<output_dir>/
├── index.html                   # 单文件静态阅读榜单（本地 file:// 直接打开）
├── Surveying the surveys.pdf    # 导出的必读文章完整原刊 PDF
└── data/
    ├── catalog.json             # 跨期汇总索引
    └── issues/
        └── 2026-11-14.json      # 单期全量评审日志（供零成本 rebuild）
```

## 开发与测试

```bash
uv run pytest
```

## 许可证与版权说明

本项目代码采用 [MIT License](LICENSE) 开源。仓库仅包含解析、评审与榜单生成工具代码，**不包含**任何《经济学人》原刊 PDF、文章全文或受版权保护的出版物内容。请使用您合法订阅获取的原刊文件并在本地运行。
