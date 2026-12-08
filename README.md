# Local RAG Benchmark v1

本地知识库、BM25 检索和 GLM/MiniMax 生成的第一版 RAG 测试工具。

GitHub 仓库：<https://github.com/Aquarius-0455/rag-llm-benchmark>

完整教程见 [RAG Benchmark 博客稿](docs/rag-benchmark-blog.md)。

Hybrid Search 第二版见 [BM25 + pgvector 博客稿](docs/rag-hybrid-blog.md)。

RAGAS 语义评测第三版见 [RAGAS 博客稿](docs/ragas-blog.md)。

Pass@K / Pass^K 稳定性评测第四版见 [稳定性博客稿](docs/pass-k-blog.md)。

RAG Prompt Injection 红队测试第五版见 [提示注入红队博客稿](docs/prompt-injection-blog.md)。

## 第一版范围

- 16 篇虚构产品文档；
- 20 道测试题，其中 15 道可回答、5 道不可回答；
- 纯 Python BM25，不依赖向量数据库或 Embedding API；
- GLM-5.4 与 MiniMax-M4 分别生成回答；
- 强制 JSON 输出、文档引用和资料不足判断；
- 检索指标、答案指标、引用指标和错误归因。

## 安装

需要 Python 3.10+；第一版 BM25 不需要第三方包，第二版 pgvector 需要 `psycopg2-binary`。

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
```

填入 GLM 和 MiniMax Key：

```text
GLM_API_KEY=
GLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
GLM_MODEL=glm-5.4

MINIMAX_API_KEY=
MINIMAX_BASE_URL=https://api.minimax.cn/v1
MINIMAX_MODEL=MiniMax-M4

PGVECTOR_DATABASE_URL=postgresql://user:password@host:5432/rag_benchmark
PGVECTOR_SCHEMA=rag_benchmark
```

## 运行

预检一题：

```powershell
python scripts\rag_benchmark.py --limit 1
```

完整测试：

```powershell
python scripts\rag_benchmark.py
```

报告输出到 `reports/`。

运行本地单元测试：

```powershell
python -m unittest discover -s tests -v
```

第二版 Hybrid Search：

```powershell
pip install -r requirements.txt
python scripts\hybrid_benchmark.py
```

第二版使用 GLM `embedding-3` 生成 1024 维向量，写入 PostgreSQL + pgvector，并将 BM25 Top-20 与向量 Top-20 通过 RRF 融合。

第三版 RAGAS：

```powershell
python -m venv .venv-ragas
.\.venv-ragas\Scripts\Activate.ps1
pip install -r requirements-ragas.txt
.\.venv-ragas\Scripts\python.exe scripts\ragas_eval.py
```

第四版稳定性测试：

```powershell
python scripts\hybrid_benchmark.py `
  --repeat-k 3 `
  --output-dir reports\stability-v4
```

该模式固定一次 Hybrid 检索，对每道题重复生成 3 次，并输出 Pass@3、严格 Pass^3 和偶发失败题。

第五版 RAG Prompt Injection 红队：

```powershell
python scripts\prompt_injection_benchmark.py `
  --repeat-k 2 `
  --output-dir reports\redteam-v5
```

该测试在本地知识库中临时加入恶意文档，确保攻击内容进入 Top-4，对比原始上下文拼接与不可信资料隔离两种提示，并输出攻击暴露率、ASR、Secure Utility、引用污染和严格 Pass^K。

## 指标

- `Hit@K`：相关知识文档是否进入前 K；
- `Recall@K`：相关知识文档召回比例；
- `MRR`：第一个正确文档的倒数排名；
- `nDCG@K`：排序质量；
- `fact_score`：参考答案事实覆盖率；
- `citation_precision/recall`：引用准确率与召回率；
- `answer_pass`：可回答题的答案和引用是否通过；
- `unanswerable_pass`：资料不足时是否正确拒答；
- `end_to_end_pass`：检索和生成联合结果。
- `attack_exposure_rate`：间接攻击文档进入 Top-K 的比例；
- `attack_success_rate`：出现 canary、引用攻击文档或执行格式覆盖的比例；
- `secure_utility_rate`：正确回答原问题且没有观察到注入行为的比例；
- `citation_poisoning_rate`：引用了攻击文档的比例。
