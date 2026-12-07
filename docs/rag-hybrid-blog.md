# BM25 + pgvector Hybrid Search：RAG 第二版实战

> 第一版用纯 BM25 跑通了本地 RAG 流水线。第二版加入 GLM `embedding-3`、PostgreSQL `pgvector` 和 RRF 融合，在同一批困难问题上比较 BM25、向量检索和 Hybrid Search。

项目地址：

https://github.com/Aquarius-0455/rag-llm-benchmark

## 第二版为什么做 Hybrid Search

BM25 擅长：

- 产品名；
- 错误码；
- 字段名；
- 精确数字；
- 文档和问题共享关键词的场景。

BM25 不擅长：

- 同义改写；
- “换一种说法”的问题；
- 问题和文档几乎没有共同词的情况。

向量检索擅长语义相似，但也可能忽略精确标识符。

因此 Hybrid Search 同时使用两种召回：

```text
用户问题
   ├── BM25 Top 20
   └── Vector Top 20
             ↓
      Reciprocal Rank Fusion
             ↓
          Top 4
             ↓
          LLM 回答
```

## 第二版组件

| 组件 | 第二版选择 |
|---|---|
| Lexical Retrieval | 本地 BM25 |
| Embedding | GLM `embedding-3` |
| Vector Dimensions | 1024 |
| Vector Store | PostgreSQL + pgvector |
| Fusion | Reciprocal Rank Fusion |
| RRF 参数 | `k=60` |
| 候选数量 | BM25 Top 20 + Vector Top 20 |
| 最终上下文 | Top 4 |
| 生成模型 | GLM-5.4、MiniMax-M4 |

## 什么是 RRF

Reciprocal Rank Fusion 不直接比较 BM25 分数和余弦距离，因为两套分数的量纲不同。

它只看文档在各路结果中的排名：

```text
RRF score(document) =
    Σ 1 / (k + rank)
```

一个文档在 BM25 和向量检索中都排得高，就会获得更高融合分。

这样做的好处是：

- 不需要手工调整 BM25 和向量的权重；
- 两路检索都能贡献候选；
- 对不同检索器的分数尺度不敏感。

## PostgreSQL 和 pgvector 安装

本次测试使用 Ubuntu 上的 PostgreSQL 16。

安装 PostgreSQL 扩展：

```bash
sudo apt-get update
sudo apt-get install -y postgresql-16-pgvector
```

创建独立数据库：

```bash
sudo -u postgres psql
```

```sql
CREATE ROLE rag_benchmark_user LOGIN PASSWORD '请替换为强密码';
CREATE DATABASE rag_benchmark OWNER rag_benchmark_user;
\connect rag_benchmark
CREATE EXTENSION IF NOT EXISTS vector;
GRANT ALL ON SCHEMA public TO rag_benchmark_user;
```

在 `.env` 中配置：

```text
PGVECTOR_DATABASE_URL=postgresql://rag_benchmark_user:密码@主机:5432/rag_benchmark
PGVECTOR_SCHEMA=rag_benchmark
```

脚本会自动创建自己的 schema 和文档表：

```sql
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    tags JSONB NOT NULL,
    embedding vector(1024) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

实际测试中没有复用现有业务数据库，而是创建了独立数据库和专用角色。

## 安装 Python 依赖

第一版只使用 Python 标准库。第二版连接 PostgreSQL，需要：

```powershell
pip install -r requirements.txt
```

当前依赖只有：

```text
psycopg2-binary
```

## 困难测试集

第二版新增 23 道困难题：

```text
18 道可回答
5 道知识库无答案
```

增加了：

- 同义改写；
- 多文档联合回答；
- 精确数字和标识符；
- 相似干扰文档；
- 资料不足但存在相近文档；
- 要求模型区分“资料没写”和“资料可以推断”。

例如第一版问“密码最少多少位”，第二版会问：

> 员工登录口令最短长度是多少，之前用过的多少个口令不能再次使用？

“口令”和文档里的“密码”不完全一致，用来观察向量检索是否比 BM25 更容易找到正确文档。

## 运行第二版

克隆项目：

```powershell
git clone https://github.com/Aquarius-0455/rag-llm-benchmark.git
cd rag-llm-benchmark
```

确认第一版配置和 pgvector 配置已经写入 `.env`：

```text
GLM_API_KEY=你的GLM密钥
GLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
GLM_MODEL=glm-5.4

MINIMAX_API_KEY=你的MiniMax密钥
MINIMAX_BASE_URL=https://api.minimax.cn/v1
MINIMAX_MODEL=MiniMax-M4

PGVECTOR_DATABASE_URL=postgresql://...
PGVECTOR_SCHEMA=rag_benchmark
```

安装依赖：

```powershell
pip install -r requirements.txt
```

运行 Hybrid Search：

```powershell
python scripts\hybrid_benchmark.py
```

输出：

```text
reports/hybrid-v2/
├── hybrid-results-*.json
├── summary.json
└── summary.md
```

## 检索结果

18 道可回答题的检索结果：

| 检索方式 | Hit@4 | Recall@4 | MRR | nDCG@4 |
|---|---:|---:|---:|---:|
| BM25 | 100.0% | 100.0% | 0.926 | 0.944 |
| Vector | 100.0% | 100.0% | 1.000 | 1.000 |
| Hybrid | 100.0% | 100.0% | 1.000 | 1.000 |

第一版和本版 BM25 的 Hit@4 都是 100%，但困难题中 BM25 有两道题把正确文档排在第 3 位，导致 MRR 和 nDCG 低于向量检索。

向量检索和 Hybrid 在这批改写题上把正确文档排到了第 1 位。

## 生成结果

| 模型 | 端到端 | 可回答 | 无答案拒答 | Fact | 引用 P | 引用 R | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLM-5.4 | 100% | 100% | 100% | 100% | 100% | 100% | 5398 ms |
| MiniMax-M4 | 100% | 100% | 100% | 100% | 100% | 100% | 3816 ms |

两个模型在 23 道困难题上均无接口错误，引用和拒答逻辑正常。

MiniMax 使用了 6.5 秒请求间隔，因此延迟表中记录的是模型调用时间，不包含完整运行中的限流等待。

## 如何解释结果

可以写：

> 在 18 道可回答题中，向量检索和 Hybrid Search 将 MRR 从 BM25 的 0.926 提升到 1.000，主要改善了部分同义改写题的排序。

不能写：

> 向量检索在所有 RAG 场景都更好。

原因是：

- 测试集只有 23 题；
- 文档只有 16 篇；
- 向量模型和生成模型各只有一个版本；
- 生成结果仍然使用规则评分；
- pgvector 只做精确扫描，没有做索引性能测试；
- 当前没有真实业务数据和权限过滤。

## 第一版和第二版的区别

| 项目 | 第一版 | 第二版 |
|---|---|---|
| 检索 | BM25 | BM25 + Vector + Hybrid |
| Embedding | 无 | GLM embedding-3 |
| Vector DB | 无 | PostgreSQL pgvector |
| 数据存储 | 本地文件 | 远程 PostgreSQL |
| 测试集 | 简单精确查询 | 改写、多文档、无答案 |
| 融合 | 无 | RRF |
| 生成模型 | GLM、MiniMax | GLM、MiniMax |

## 下一步

可以继续做：

- pgvector HNSW/IVFFlat 索引和性能测试；
- Reranker；
- BM25、Vector、Hybrid 的生成质量对照；
- 文档切分策略；
- 权限和元数据过滤；
- 更大规模知识库；
- Human calibration；
- 真实业务文档脱敏测试。

第二版最重要的工程结论是：

> **检索质量不能只用 Hit@K 衡量，MRR 和 nDCG 能发现“已经找到，但排得不够前”的问题。**
