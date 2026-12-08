# 极简 RAG 知识库 Demo（云端 API + 本地 Qdrant）

这是一个面向学习与快速验证的最小可运行 RAG 系统，目录按**工程职责与 RAG 两阶段架构**分为 5 层：

```text
simple_rag/
├── .env / .env.example           # 密钥与模型配置（.env 已忽略）
├── README.md                     # 使用说明
├── rag/                          # ① 核心业务层（纯 Python 包）
│   ├── config.py                 #    配置加载与校验
│   ├── indexing/loader.py        #    离线解析（.docx/.pdf/.md/.txt）与递归分块
│   ├── storage/vector_store.py   #    Qdrant 本地持久化、MD5 增量判重与过滤检索
│   └── retrieval/engine.py       #    召回、阈值拒答、[1][2] 引用组装与 LLM 生成
├── scripts/                      # ② 命令行入口层（CLI）
│   ├── ingest.py                 #    离线批量入库入口
│   └── ask.py                    #    命令行单次问答与白盒调试入口
├── web/                          # ③ Web 交互界面层（UI）
│   └── app.py                    #    Streamlit 问答与白盒调试台
├── docs/                         # ④ 文档与架构图谱层
│   └── architecture.(md|svg|png) #    系统架构与文件映射图
└── vectordb/ & data/             # ⑤ 运行期数据层（索引与上传文档）
```

详细架构图见 [docs/architecture.md](./docs/architecture.md) 与 [docs/architecture.png](./docs/architecture.png)。

---

## 快速开始（Windows PowerShell）

### 1. 激活虚拟环境并配置 `.env`
```powershell
# 在项目根目录（LLM_RAG）下执行
.\.venv\Scripts\Activate.ps1
Copy-Item simple_rag\.env.example simple_rag\.env
```
用记事本或编辑器打开 `simple_rag\.env`，填入你的真实 `API_KEY` 与有额度的模型 ID（支持阿里云百炼、硅基流动、智谱、DeepSeek 混搭或本地 Ollama）。

> **数据安全提示**：使用公有云 API 时，请仅使用公开文档或脱敏样例做测试，切勿上传涉密或未公开资料。

### 2. 离线建库（导入你的测试文档）
```powershell
python simple_rag\scripts\ingest.py <你的文档路径，例如 sample.docx 或 simple_rag\data>
```
再次运行同一条命令时，会自动通过 MD5 识别文件未修改并跳过；如需强制重建，在末尾加 `--force`。

### 3. 命令行快速问答与白盒调试
```powershell
# 知识库内问题（测试召回与引用标注）
python simple_rag\scripts\ask.py "RAG的元数据建议包含哪些字段？" --show-prompt

# 知识库外问题（测试低分拒答机制）
python simple_rag\scripts\ask.py "今天北京的天气是多少度？"
```

### 4. 启动 Web 界面
```powershell
streamlit run simple_rag\web\app.py
```
启动后会自动在浏览器打开本地问答页面，支持上传更多文档、按文档过滤、调节 `Top-K` 与相似度拒答阈值，并可随时展开查看每条回答对应的召回原文、相似度打分与最终 Prompt。
