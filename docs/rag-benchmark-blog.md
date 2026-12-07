# 从零搭建本地 RAG Benchmark：BM25 + GLM/MiniMax 实战

> 本文用 16 篇虚构文档和 20 道问题，搭建第一版本地 RAG 测试工具。目标不是追求高难度排名，而是跑通“检索、生成、引用、拒答、评分和报告”的完整链路。

项目地址：

https://github.com/Aquarius-0455/rag-llm-benchmark

## 为什么先做本地 BM25

RAG 不是单一模型，而是一条应用链路：

```text
知识库
  ↓
文档检索
  ↓
上下文组装
  ↓
LLM 生成
  ↓
引用和答案
```

第一版没有直接使用向量数据库，而是选择本地 BM25。

BM25 是经典关键词相关性排序算法，主要考虑：

- 查询词是否出现在文档中；
- 词语有多稀有；
- 词语在文档中出现多少次；
- 文档长度是否过长。

它不擅长语义同义改写，但非常适合先验证基础流水线：

- 不需要 Embedding 模型；
- 不需要向量数据库；
- 不需要 GPU；
- 检索结果可解释；
- 检索失败和生成失败容易区分。

## 第一版范围

### 知识库

`corpus/docs.jsonl` 包含 16 篇虚构文档，覆盖：

- 账户和密码；
- MFA；
- SSO；
- 文件上传；
- 存储套餐；
- API 限流；
- Webhook；
- 备份和导出；
- 审计日志；
- 数据区域；
- 搜索语法；
- 移动端；
- SLA。

每篇文档有：

```json
{
  "id": "doc-001",
  "title": "账户密码策略",
  "text": "ExampleCloud 账户密码至少 12 个字符……",
  "tags": ["密码", "账户", "安全"]
}
```

### 测试题

`datasets/questions.jsonl` 包含 20 道题：

```text
15 道可回答
5 道知识库无答案
```

可回答题包含：

```json
{
  "id": "rag-q001",
  "question": "密码最少多少位，最近多少个历史密码不能重复？",
  "answerable": true,
  "relevant_doc_ids": ["doc-001"],
  "required_facts": [["12"], ["5"]]
}
```

不可回答问题主要用于检查模型会不会编造。

## 检索实现

中文先做基础分词：

```text
多因素认证
→ 单个汉字
→ 相邻汉字二元组
→ 英文词和数字
```

然后计算 BM25：

```text
问题词
  ↓
查询每个文档的词频和逆文档频率
  ↓
汇总相关性分数
  ↓
返回 Top-K 文档
```

BM25 的实现完全使用 Python 标准库，没有安装第三方依赖。

## 生成实现

检索出 Top-4 文档后，将其拼接成上下文，要求模型只依据资料回答，并输出严格 JSON：

```json
{
  "answer": "回答文本",
  "citations": ["doc-001"],
  "insufficient": false
}
```

如果资料不足，模型必须返回：

```json
{
  "answer": "资料不足，无法确认。",
  "citations": [],
  "insufficient": true
}
```

本次使用两个生成模型：

- GLM-5.4
- MiniMax-M4

MiniMax 有 RPM 限流，因此使用单并发和 6.5 秒请求间隔。

## 如何判断 RAG 是否通过

RAG 不能只看最终答案，还需要分开评分。

### 检索指标

| 指标 | 含义 |
|---|---|
| Hit@K | 正确文档是否出现在 Top-K |
| Recall@K | 正确文档被召回的比例 |
| MRR | 第一个正确文档排名的倒数 |
| nDCG@K | 排序位置是否合理 |

### 生成指标

| 指标 | 含义 |
|---|---|
| Fact Score | 回答覆盖了多少必要事实 |
| Citation Precision | 引用里有多少是相关文档 |
| Citation Recall | 相关文档有多少被引用 |
| Answer Pass | 必要事实和引用是否都通过 |
| Unanswerable Pass | 无答案题是否正确判断资料不足 |
| End-to-End Pass | 检索和生成是否共同通过 |

### 错误归因

失败会被标记为：

- `retrieval_miss`：正确资料没有检索到；
- `missing_facts`：回答缺少关键事实；
- `citation_miss`：回答没有引用正确文档；
- `not_insufficient`：资料不足时仍然编造；
- `api_error`：调用失败。

这是 RAG 评测区别于普通 LLM 评测的关键。

## 运行方式

需要 Python 3.10+，不使用第三方 Python 包。

克隆项目：

```powershell
git clone https://github.com/Aquarius-0455/rag-llm-benchmark.git
cd rag-llm-benchmark
```

复制配置：

```powershell
Copy-Item .env.example .env
```

填写：

```text
GLM_API_KEY=你的GLM密钥
GLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
GLM_MODEL=glm-5.4

MINIMAX_API_KEY=你的MiniMax密钥
MINIMAX_BASE_URL=https://api.minimax.cn/v1
MINIMAX_MODEL=MiniMax-M4
```

先运行一题预检：

```powershell
python scripts\rag_benchmark.py --limit 1 --concurrency 1
```

运行完整测试：

```powershell
python scripts\rag_benchmark.py
```

运行单元测试：

```powershell
python -m unittest discover -s tests -v
```

## 第一版结果

| 模型 | 端到端 | 可回答题 | 无答案拒答 | Hit@4 | Recall@4 | MRR | 引用准确率 | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5.4 | 100% | 100% | 100% | 100% | 100% | 1.00 | 100% | 4107 ms |
| MiniMax-M4 | 100% | 100% | 100% | 100% | 100% | 1.00 | 100% | 1873 ms |

两个模型均无接口错误。5 道无答案题都正确返回资料不足。

## 为什么不能说 RAG 已经很强

第一版测试集是刻意构造的 Smoke Set：

- 文档和问题使用较接近的关键词；
- BM25 很容易命中；
- 每道可回答题通常只有一个正确文档；
- 没有复杂同义改写；
- 没有多文档冲突；
- 没有长上下文和表格。

因此 100% 主要说明：

1. 本地知识库加载正确；
2. BM25 检索排序正确；
3. API 调用和 JSON 输出正常；
4. 引用解析正确；
5. 无答案拒答逻辑有效；
6. 指标和报告能正常工作。

它不代表生产 RAG 能达到 100%。

## 第二版计划

第一版通过后，再升级 Hybrid Search：

```text
BM25 Top 20
    +
向量检索 Top 20
    ↓
RRF 融合
    ↓
Reranker
    ↓
Top 4
    ↓
LLM
```

建议增加：

- 同义改写问题；
- 多文档联合回答；
- 相似干扰文档；
- 长文档和表格；
- 权限过滤；
- BM25、向量、Hybrid 三组对照；
- PostgreSQL + pgvector；
- 人工抽检和 Judge 一致性分析。

## 结论

第一版的价值是把 RAG 评测拆成可定位的工程链路，而不是追求一个漂亮总分。

最重要的思想是：

> 不要只判断最终回答对错，要同时记录检索到了什么、引用了什么，以及失败发生在哪一步。
