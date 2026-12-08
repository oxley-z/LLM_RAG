# 极简 RAG 系统架构与分层文件映射图

## 系统架构与数据流图（Mermaid）

```mermaid
flowchart TB
    subgraph Offline["离线数据准备阶段（建库）"]
        DOC["原始文档输入\n.docx / .pdf / .md / .txt"] --> LOADER["rag/indexing/loader.py\n解析正文/表格/页码 + 递归分块 + 元数据"]
        LOADER --> STORE["rag/storage/vector_store.py\nMD5增量判重 + 分批调Embedding + Qdrant持久化"]
        INGEST["scripts/ingest.py\n命令行一键入库入口"] -.调用.-> LOADER
        INGEST -.调用.-> STORE
    end

    subgraph Online["在线应用阶段（检索与生成）"]
        Q["用户提问 / scripts/ask.py\n命令行单次问答与白盒调试"] --> ENGINE["rag/retrieval/engine.py\n查询向量化 → Qdrant检索与过滤 → 阈值拒答\n→ 带[1][2]出处组装 → 调LLM流式/非流式生成"]
        STORE <--> ENGINE
        APP["web/app.py (Streamlit Web界面)\n文档上传入库 + 多轮流式对话 + 白盒召回与Prompt调试"] <--> ENGINE
        APP -.上传入库.-> STORE
    end

    CFG["rag/config.py + .env\n统一管理 API Key / 模型名 / 分块与检索参数"] -.提供配置.-> STORE
    CFG -.提供配置.-> ENGINE
```

## 分层目录与文件职责速查

| 分层 | 路径 | 主要职责 |
| :--- | :--- | :--- |
| **核心业务层** | `rag/config.py` | 统一加载 `simple_rag/.env` 与分块/检索超参 |
| **核心业务层** | `rag/indexing/loader.py` | 解析 `.docx`（段落+表格+章节层级）、`.pdf`（页码）、`.md/.txt` 并递归分块 |
| **核心业务层** | `rag/storage/vector_store.py` | 本地持久化 Qdrant、MD5 增量判重、分批调 Embedding 与元数据过滤检索 |
| **核心业务层** | `rag/retrieval/engine.py` | 查询召回、低分阈值拒答、`[1][2]` 出处组装、防幻觉 Prompt 与 LLM 生成 |
| **命令行入口层** | `scripts/ingest.py` | 离线建库命令行入口（支持单文件/目录扫描与 `--force`） |
| **命令行入口层** | `scripts/ask.py` | 命令行单次问答与白盒召回/Prompt 调试入口 |
| **Web 界面层** | `web/app.py` | Streamlit Web 问答台（上传入库、流式输出、白盒调试面板） |
| **文档图谱层** | `docs/architecture.*` | 架构图源码（Markdown/Mermaid）、矢量图（SVG）与高清图（PNG） |
| **运行期数据层** | `vectordb/`、`data/` | 本地 Qdrant 向量索引与 Web 上传文档缓存（已加入 `.gitignore`） |

> 同目录下已同步生成高清图片 [architecture.png](./architecture.png) 与矢量图 [architecture.svg](./architecture.svg)，可直接打开预览或插入到 Word/PPT 中。
