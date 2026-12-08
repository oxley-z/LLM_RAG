# `simple_rag/` 内部目录与文件说明

> 环境搭建、`.env` 配置及完整运行命令请参阅仓库根目录 [../README.md](../README.md)。

本目录按 **工程职责 + RAG 两阶段架构** 划分为 5 层，便于对照原理逐模块阅读和扩展。

---

## 一、目录层级

```text
simple_rag/
├── .env.example                  # API Key、模型名与 RAG 超参配置模板
├── .gitignore                    # 目录级忽略规则（屏蔽 .env、vectordb、data）
├── README.md                     # 本文件：内部文件与模块职责说明
│
├── rag/                          # ① 核心业务层（纯 Python 包）
│   ├── __init__.py
│   ├── config.py                 # 配置加载与 API Key 校验
│   ├── indexing/                 # 离线数据准备层
│   │   ├── __init__.py
│   │   └── loader.py             # 多格式文档解析与递归分块
│   ├── storage/                  # 向量存储层
│   │   ├── __init__.py
│   │   └── vector_store.py       # Qdrant 本地持久化、增量入库与过滤检索
│   └── retrieval/                # 在线检索与生成层
│       ├── __init__.py
│       ├── router.py             # 零副作用前置规则路由（0ms 拦截寒暄/致谢/无效短句）
│       └── engine.py             # 召回、阈值拒答、上下文组装与 LLM 生成
│
├── scripts/                      # ② 命令行入口层（CLI）
│   ├── ingest.py                 # 离线批量入库命令行入口
│   └── ask.py                    # 命令行单次问答与白盒调试入口
│
├── web/                          # ③ Web 交互界面层（UI）
│   └── app.py                    # Streamlit 问答与白盒调试台
│
├── docs/                         # ④ 文档与架构图谱层
│   ├── architecture.md           # Mermaid 架构源码与职责速查表
│   ├── architecture.svg          # 系统架构矢量图
│   ├── architecture.png          # 系统架构高清图（2400×1520）
│   ├── execution_flow.svg        # 函数级代码执行流程矢量图
│   ├── execution_flow.png        # 函数级代码执行流程高清图（3680×3120）
│   └── execution_flow.html       # 函数级代码执行流程交互版（离线即用）
│
├── tests/                        # ⑤ 离线自动化测试层（unittest / pytest 兼容）
│   ├── test_config.py            # 配置加载与 API Key 校验测试
│   ├── test_loader.py            # Word/PDF/MD/TXT 解析、递归分块与长表格补表头测试
│   ├── test_router.py            # 前置规则路由拦截覆盖与零误杀测试
│   └── test_storage_and_engine.py# 本地 Qdrant 增量入库/过滤与 RAGEngine 全链路集成测试
│
├── data/                         # ⑥ 运行期数据层：Web 上传文档缓存（不入 Git）
└── vectordb/                     # ⑥ 运行期数据层：本地 Qdrant 向量索引（不入 Git）
```

---

## 二、核心模块说明

### 1. 核心业务层（`rag/`）
- **`rag/config.py`**：集中读取 `simple_rag/.env` 中的接口地址、密钥、模型名称及分块/检索超参（如 `CHUNK_SIZE`、`EMBEDDING_BATCH_SIZE`、`TOP_K`、`SCORE_THRESHOLD`），并提供启动前密钥校验。
- **`rag/indexing/loader.py`**：
  - `.docx`：按文档原始顺序提取段落与表格，识别中英文标题样式维护 `section_path` 面包屑，超长表格按行切分并自动补全表头；
  - `.pdf`：基于 `pymupdf` 逐页提取正文并保留 `page` 页码；
  - `.md` / `.txt`：按 `#` 标题记录章节层级；
  - 统一执行带重叠的递归分块，并在向量化文本头部拼入文档名与章节路径前缀。
- **`rag/storage/vector_store.py`**：
  - 封装 Qdrant 本地文件模式与新版 `query_points` 检索接口；
  - 按批次调用 OpenAI 兼容 Embedding 接口（内置 429 限流退避重试），首次入库自动适配向量维度；
  - 维护 `vectordb/manifest.json`，基于文件 MD5 跳过未修改文档，更新同名文档时按 `doc_id` 先删旧切片再写入新切片，同时校验建库与查询两端 Embedding 模型一致性。
- **`rag/retrieval/router.py`**：
  - 零副作用前置规则路由（0ms、零网络调用）：严格全句匹配拦截寒暄、致谢、道别、身份询问与纯标点/纯数字无效输入，直接跳过 Embedding 与向量库；带实际问题的句子（如“你好，请问 RAG 元数据有哪些字段？”）完整放行，确保零误杀。
- **`rag/retrieval/engine.py`**：
  - 串联在线问答链路：前置规则路由 → 查询召回 → 低于相似度阈值直接触发规范拒答 → 去重与字符预算裁剪 → 挂载 `[1][2]` 出处编号 → 注入四段式防幻觉 Prompt → 调用 LLM 流式/非流式生成。

### 2. 入口与界面层（`scripts/`、`web/`）
- **`scripts/ingest.py`**：扫描单个文件或目录调用 `LocalVectorStore.upsert_file` 执行增量入库，支持 `--force` 强制重建。
- **`scripts/ask.py`**：调用 `RAGEngine.ask` 在终端输出回答、白盒召回明细与可选的完整 Prompt（`--show-prompt`）。
- **`web/app.py`**：基于 Streamlit 提供文档上传入库、已入库清单管理、元数据过滤、`Top-K`/阈值滑块调节、流式回答展示及可展开的白盒调试面板。

### 3. 架构与执行流程图谱（`docs/`）
- 系统分层与数据流向见 [docs/architecture.md](./docs/architecture.md) 与 [docs/architecture.png](./docs/architecture.png)。
- 函数级代码执行流程与核心代码注解见 [docs/execution_flow.png](./docs/execution_flow.png) 及交互版 [docs/execution_flow.html](./docs/execution_flow.html)。

### 4. 离线自动化测试（`tests/`）
- 使用内置 `unittest`（零额外依赖，同时兼容 `pytest`），覆盖配置、文档解析分块、零副作用规则路由、本地 Qdrant 隔离读写与 `RAGEngine` 同步/流式 Mock 链路。
- 在仓库根目录运行：`.\.venv\Scripts\python.exe -m unittest discover -s simple_rag\tests -v`。
