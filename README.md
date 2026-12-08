# LLM_RAG

一个面向学习与工程实践的**极简大模型 RAG（检索增强生成）知识库系统**，采用 **云端 OpenAI 兼容 API（Embedding + LLM）+ 本地持久化 Qdrant 向量数据库 + Streamlit 白盒调试界面**，在普通 Windows 电脑上即可零显卡、零 Docker 快速跑通。

---

## 一、仓库结构

```text
LLM_RAG/
├── README.md                  # 本文件：环境配置与完整使用说明
├── requirements.txt           # 核心 Python 运行依赖清单（支持 pip 一键安装）
├── .gitignore                 # 忽略 resources/、.venv、.env、本地向量库与临时文件
├── plan/                      # 项目阶段规划与演进路线文档（纳入 Git）
├── resources/                 # 存放用于构建向量库的本地原始资料（不上传 Git）
└── simple_rag/                # 极简 RAG 核心实现（按 5 层目录拆分）
    ├── README.md              # 内部目录结构与模块文件说明
    ├── .env.example           # 云端 API 与模型参数配置模板
    ├── rag/                   # 核心业务包（配置 / 解析分块 / 向量存储 / 路由与检索生成）
    ├── scripts/               # 命令行入口（离线建库、命令行问答调试）
    ├── web/                   # Streamlit Web 交互与白盒调试界面
    ├── docs/                  # 系统架构与函数级执行流程图谱（md / svg / png / html）
    └── tests/                 # 离线自动化单元测试与端到端冒烟测试套件
```

> 各源码文件的详细职责与数据流向请查看 [simple_rag/README.md](./simple_rag/README.md) 及架构图 [simple_rag/docs/architecture.png](./simple_rag/docs/architecture.png)。

---

## 二、环境配置（Windows PowerShell）

### 1. 基础要求
- **操作系统**：Windows 10/11（Linux / macOS 同样适用）
- **Python 版本**：推荐 **Python 3.10 ~ 3.12**（如使用更新版本且无编译报错也可正常运行）
- **硬件要求**：调用云端 API 时无需独立显卡，普通办公电脑即可

### 2. 创建并激活虚拟环境
在项目根目录（`LLM_RAG`）下打开 PowerShell：

```powershell
# 创建项目独立虚拟环境（如安装了多版本 Python，可用 py -3.12 -m venv .venv）
python -m venv .venv

# 激活虚拟环境
.\.venv\Scripts\Activate.ps1
```

> 若提示“在此系统上禁止运行脚本”，先执行一次下方命令后重新激活：
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### 3. 安装依赖包
在已激活 `(.venv)` 的窗口中通过 `requirements.txt` 一键安装核心依赖（使用清华镜像源加速）：

```powershell
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 4. 环境自检
```powershell
python -c "import openai, qdrant_client, docx, pymupdf, dotenv, streamlit; print('ALL OK! Python:', __import__('sys').version)"
```
输出 `ALL OK!` 即说明本地依赖全部就绪。

---

## 三、配置云端 API（`.env`）

复制配置模板为 `.env`：

```powershell
Copy-Item simple_rag\.env.example simple_rag\.env
```

打开 `simple_rag\.env`，填入你的真实密钥与模型名称（`.env` 已被 `.gitignore` 忽略，不会提交到 Git）：

- **一站式平台（推荐，一个 Key 同时调 Embedding + LLM）**：
  - **阿里云百炼**：`BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`，Embedding 可选 `text-embedding-v4` 或 `qwen3.7-text-embedding-flash`，LLM 可选 `qwen-plus` / `qwen-turbo` / `qwen-flash`；
  - **硅基流动**：`BASE_URL=https://api.siliconflow.cn/v1`，Embedding 可选 `BAAI/bge-m3`，LLM 可选 `deepseek-ai/DeepSeek-V3` 等。
- **混搭不同平台**：可在 `.env` 中取消 `LLM_BASE_URL` / `LLM_API_KEY` 或 `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` 的注释分别指定。
- **纯本地离线（Ollama）**：将 `BASE_URL` 改为 `http://localhost:11434/v1`，`API_KEY` 填 `ollama`，模型名改为本地已拉取的 Embedding 与对话模型即可。

> **数据安全提醒**：使用公有云 API 时，文本切片会通过网络发送到对应服务商。请仅使用公开资料或脱敏文档做测试，**切勿上传涉密或未公开的内部资料**。

---

## 四、使用方法

以下命令均在项目根目录（`LLM_RAG`）且已激活 `(.venv)` 下执行：

### 1. 离线建库（支持 `.docx` / `.pdf` / `.md` / `.txt`）
```powershell
# 导入单个文件或整个目录
python simple_rag\scripts\ingest.py resources\

# 如需忽略 MD5 缓存强制重新解析入库，追加 --force
python simple_rag\scripts\ingest.py <文档路径> --force
```
- 同一文件未修改时再次运行会自动跳过，避免重复调用 Embedding API；
- 向量索引默认持久化在 `simple_rag/vectordb/`，**建库与提问必须使用同一个 Embedding 模型**。

### 2. 命令行问答与白盒调试
```powershell
# 常规问答并打印发给大模型的完整 Prompt 与召回得分
python simple_rag\scripts\ask.py "你的问题" --show-prompt

# 可选参数：指定 Top-K、拒答阈值或按文件名过滤
python simple_rag\scripts\ask.py "你的问题" --top-k 5 --threshold 0.35 --source sample.docx
```

### 3. 启动 Web 问答与白盒调试界面
```powershell
streamlit run simple_rag\web\app.py
```
> 若重命名过项目目录导致 `streamlit.exe` 提示路径异常，可改用模块方式启动：
> ```powershell
> .\.venv\Scripts\python.exe -m streamlit run simple_rag\web\app.py
> ```

Web 界面支持上传文档并增量入库、管理已入库文档清单、按文档过滤检索、实时调节 `Top-K` 与相似度拒答阈值，以及在每条回答下方展开查看**召回原文、相似度打分与最终组装的 Prompt**。

> **本地模式并发提示**：Qdrant 本地文件模式同一时刻仅允许一个进程读写 `simple_rag/vectordb/`。若 Web 界面正在运行，请在停止 Web 进程后再通过命令行脚本读写同一向量库。

---

## 五、运行离线自动化测试

项目内置了零网络、零 API 消耗的离线单元测试与端到端集成测试（兼容 Python 标准库 `unittest` 与 `pytest`），在项目根目录执行即可验证全部核心模块：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s simple_rag\tests -v
```
