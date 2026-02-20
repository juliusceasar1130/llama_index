# LlamaIndex RAG 对比系统

基于 LlamaIndex 构建的 RAG 问答系统，支持 **纯向量检索** 与 **混合检索（向量 + BM25）** 的对比评测。

## 系统架构

```
用户问题
   │
   ├──→ 纯向量检索 (Dense Embedding Only)
   │       └── NVIDIA Embedding → Milvus ANN Search → Top-K → DeepSeek LLM → 回答
   │
   └──→ 混合检索 (Dense + BM25 Sparse)
           ├── NVIDIA Embedding → Milvus ANN Search ─┐
           └── BM25 jieba 分词 → 全文检索 ───────────┤
                                                      └── RRFRanker 融合 → Top-K → DeepSeek LLM → 回答
```

## 技术栈

| 组件 | 技术选型 | 用途 |
|---|---|---|
| LLM | DeepSeek (`deepseek-chat`) | 语言生成 |
| Embedding | NVIDIA (`nvidia/nv-embedqa-e5-v5`, 1024 dim) | 稠密向量编码 |
| 向量数据库 | Milvus Standalone (Docker) | 向量存储与检索 |
| 稀疏检索 | BM25 内置函数 + jieba 中文分析器 | 全文关键词检索 |
| 融合排序 | RRFRanker (k=60) | 多路召回结果融合 |
| 框架 | LlamaIndex | RAG 编排 |

---

## 环境要求

- **Python**: 3.11（Conda 环境 `py311_llamaindex`）
- **Docker**: 用于运行 Milvus 服务

### Conda 环境

```bash
conda activate py311_llamaindex
```

### 环境变量

在项目根目录创建 `.env` 文件：

```env
# LLM
DEEPSEEK_API_KEY="your-deepseek-api-key"
DEEPSEEK_API_BASE="https://api.deepseek.com/v1"

# Embedding
NVIDIA_API_KEY="your-nvidia-api-key"
```

---

## Docker 镜像版本

> 版本来源：[Milvus 官方 GitHub docker-compose.yml](https://github.com/milvus-io/milvus/blob/master/deployments/docker/standalone/docker-compose.yml)（2026-02-19 确认）

| 组件 | 镜像 | 版本 | 说明 |
|---|---|---|---|
| **Milvus** | `milvusdb/milvus` | `v2.6.11` | 向量数据库，v2.5+ 支持 BM25 内置函数 |
| **etcd** | `quay.io/coreos/etcd` | `v3.5.25` | 元数据存储，修复稳定性和性能问题 |
| **MinIO** | `minio/minio` | `RELEASE.2024-05-28T17-19-04Z` | 对象存储，修复多个 CVE 安全漏洞 |

> [!IMPORTANT]
> Milvus **v2.5+** 才支持 `BM25BuiltInFunction` 内置全文检索。如使用低版本（如 v2.4），创建稀疏索引时会报错：
> `MilvusException: only IP is the supported metric type for sparse index`

### 启动 / 停止 Milvus

```bash
# 启动（项目根目录下执行）
docker compose up -d

# 停止
docker compose down

# 查看状态
docker ps --filter "name=milvus"
```

服务端口：
- `19530` — Milvus gRPC 端口（代码连接用）
- `9091` — Milvus 健康检查端口

---

## 代码兼容性检查

以下为 `llamaindex_rag_compare.py` 与 Milvus v2.6.11 的兼容性验证结果：

| 检查项 | 代码用法 | 要求 | 结果 |
|---|---|---|---|
| `BM25BuiltInFunction` | ✅ 已使用 | Milvus 2.5+ | ✅ 兼容 |
| `analyzer_params` | `{"tokenizer": "jieba", "filter": ["cnalphanumonly"]}` | 官方支持的简写格式 | ✅ 兼容 |
| `enable_sparse=True` | ✅ 开启 | 混合检索必须 | ✅ 兼容 |
| `sparse_embedding_function` | 传入 `BM25BuiltInFunction` 实例 | 正确传参方式 | ✅ 兼容 |
| `similarity_metric="IP"` | 设为 IP | 仅作用于稠密向量索引，稀疏索引 metric 由代码自动设为 `BM25` | ✅ 无冲突 |
| `hybrid_ranker="RRFRanker"` | RRF 融合排序 | Milvus 2.4+ 支持 | ✅ 兼容 |
| `vector_store_query_mode="hybrid"` | 混合查询模式 | LlamaIndex 标准参数 | ✅ 兼容 |

---

## 项目结构

```
llamaindex/
├── llamaindex_rag_compare.py   # 主脚本：纯向量 vs 混合检索对比
├── docker-compose.yml          # Milvus Docker 编排文件
├── .env                        # API Key 配置（不要提交到 Git）
├── 01需求.md                    # 需求文档
├── README.md                   # 项目说明（本文件）
├── data/
│   └── examples/               # 训练数据（JSON 格式）
│       ├── example_ddl.json          # DDL 表结构定义
│       ├── example_documentation.json # 业务文档说明
│       └── example_sql_example.json  # SQL 示例查询
├── etcd/                       # etcd 持久化数据（Docker Volume）
├── milvus/                     # Milvus 持久化数据（Docker Volume）
└── minio/                      # MinIO 持久化数据（Docker Volume）
```

---

## 快速开始

### 1. 启动 Milvus

```bash
docker compose up -d
```

### 2. 配置环境变量

确保 `.env` 中填写了 `DEEPSEEK_API_KEY` 和 `NVIDIA_API_KEY`。

### 3. 运行对比测试

```bash
conda activate py311_llamaindex
python llamaindex_rag_compare.py
```

### 4. 查看输出

程序会依次执行：
1. 加载 `data/examples/` 下的 JSON 数据
2. 使用 `SentenceSplitter` 切分文档节点（chunk_size=512）
3. 构建纯向量索引（Collection: `rag_vector_only`）
4. 构建混合索引（Collection: `rag_hybrid`，BM25 + jieba 中文分词）
5. 用相同问题分别查询两套引擎，输出对比结果（含检索节点、Score、耗时）

---

## 数据格式

JSON 文件格式规范：

```json
[
  {
    "document": "文本内容...",
    "metadata": {
      "type": "ddl",
      "table_name": "orders"
    }
  }
]
```

- `document`（或 `text`）：文本正文，用于 Embedding 和 BM25 索引
- `metadata`：自定义元数据，会随节点一起存储到 Milvus
