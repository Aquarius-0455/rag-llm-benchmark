# 用 RAGAS 交叉验证 Hybrid RAG：语义评分和确定性指标差多少

> 第二版已经用 BM25、向量检索和 pgvector 跑通 Hybrid Search。本文不重新生成候选回答，而是复用已有结果，用 RAGAS 评估忠实度、相关性、上下文质量和答案正确性。

项目地址：

https://github.com/Aquarius-0455/rag-llm-benchmark

## RAGAS 是什么

RAGAS 不是检索器，也不是向量数据库，而是 RAG 语义评测框架。

它主要判断：

- 回答是否忠实于检索上下文；
- 回答是否真正回应用户问题；
- 检索内容是否相关；
- 回答所需信息是否被上下文覆盖；
- 回答是否和标准答案一致。

第二版的确定性指标擅长判断“有没有找到正确文档、引用是否正确”；RAGAS 补的是“回答和上下文的语义质量”。

## 和确定性指标的关系

| 确定性指标 | RAGAS 指标 |
|---|---|
| Hit@K | Context Recall 的一部分 |
| MRR、nDCG | Context Precision 的排序辅助 |
| 必含事实 | Answer Correctness |
| 引用准确率 | Context Precision |
| 回答是否基于资料 | Faithfulness |
| 回答是否切题 | Answer Relevancy |

RAGAS 不替代确定性指标。硬格式、引用 ID、无答案拒答仍然由规则确认。

## 本次评测数据

直接复用 Hybrid v2 的已有结果：

```text
18 道可回答题 × 2 个模型 = 36 个回答
```

每条数据包含：

- question；
- answer；
- retrieved contexts；
- reference answer。

无答案题不进入本轮 RAGAS 评测，因为它们需要单独的拒答规则判断。

## 安装 RAGAS

本次固定版本：

```text
ragas==0.4.4
```

RAGAS 依赖较多，建议使用 Python 3.12 或 3.13 的独立虚拟环境。

```powershell
cd C:\Users\limin.cao\Desktop\rag-benchmark

python -m venv .venv-ragas
.\.venv-ragas\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements-ragas.txt
```

如果本机只有较新的 Python 版本，导致依赖解析或二进制包安装失败，可以使用 Python 3.12 创建虚拟环境。本次实验使用 Python 3.12.16 安装成功。

安装后检查：

```powershell
python -c "import ragas; print(ragas.__version__)"
```

预期输出：

```text
0.4.4
```

## 配置 Judge 和 Embedding

RAGAS 本轮使用 GLM：

```text
Judge LLM: glm-5.4
Embedding: embedding-3
Base URL: https://open.bigmodel.cn/api/paas/v4
```

`.env` 中需要：

```text
GLM_API_KEY=你的GLM密钥
GLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
GLM_MODEL=glm-5.4
```

项目通过 `AsyncOpenAI` 创建 OpenAI 兼容客户端，再交给 RAGAS 的：

```python
llm = llm_factory("glm-5.4", provider="openai", client=client)
embeddings = embedding_factory(
    "openai",
    model="embedding-3",
    client=client,
)
```

Judge 输出上限设置为 4096 Token，避免复杂题的结构化输出被截断。

## 评测指标

| 指标 | 作用 |
|---|---|
| Faithfulness | 回答中的陈述是否被检索上下文支持 |
| Answer Relevancy | 回答是否真正回应用户问题 |
| Context Precision | 检索上下文对参考答案是否有用 |
| Context Recall | 参考答案中的信息是否被上下文覆盖 |
| Answer Correctness | 回答与参考答案的事实和语义一致性 |

## 运行

```powershell
cd C:\Users\limin.cao\Desktop\rag-benchmark

.\.venv-ragas\Scripts\python.exe scripts\ragas_eval.py `
  --concurrency 3 `
  --output-dir reports\ragas-v3
```

脚本会读取 `reports/hybrid-v2/` 下最新的 Hybrid 结果。

输出：

```text
reports/ragas-v3/
├── ragas-results-*.json
├── summary.json
└── summary.md
```

## 结果

| 模型 | N | Errors | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLM-5.4 | 18 | 0 | 0.920 | 0.773 | 0.944 | 1.000 | 0.873 |
| MiniMax-M4 | 18 | 0 | 0.929 | 0.812 | 0.944 | 1.000 | 0.928 |

最终 36 条回答全部完成，没有指标错误。

## 结果分析

### Context Recall

两个模型都是 `1.000`。

这说明 Hybrid v2 的 Top-4 上下文已经覆盖了参考答案中的必要信息。与上一篇的 Recall@4=100% 一致。

### Context Precision

两个模型都是 `0.944`，略低于确定性 Recall。

原因是个别多文档题虽然检索到了信息，但 RAGAS 认为某些上下文片段对参考答案的帮助有限。

例如 `rag-h017` 同时需要离线缓存和存储套餐信息。GLM 回答正确，但 RAGAS 对其中一个上下文的 Precision 判断为 0，拉低了平均值。

这说明：

> 检索到了信息，不等于每个上下文片段都有用。

### Faithfulness

GLM 为 `0.920`，MiniMax 为 `0.929`。

两者都较高，但并非 1.000。RAGAS 会把回答拆成多个陈述，再逐条判断是否能由上下文支持。因此少量补充性表述可能被判定为不完全忠实。

### Answer Relevancy

GLM 为 `0.773`，MiniMax 为 `0.812`。

这个指标对简短、直接的回答通常比较友好。GLM 的个别回答虽然事实正确，但加入了额外解释，降低了问题相关性分数。

### Answer Correctness

GLM 为 `0.873`，MiniMax 为 `0.928`。

这与确定性结果正好形成对比：

```text
确定性答案通过率：两个模型都是 100%
RAGAS 答案正确性：GLM 0.873，MiniMax 0.928
```

确定性规则只检查必含事实和引用；RAGAS 还会比较完整语义。这说明：

> “必要事实都出现了”不等于“回答和标准答案完全一致”。

## 为什么两套结果不同

### 确定性评分更严格的地方

- JSON 合法性；
- 字段和数组长度；
- 引用文档 ID；
- 禁止事实；
- 无答案时必须拒答。

### RAGAS 更严格的地方

- 回答是否逐句被上下文支持；
- 语义是否完整；
- 是否真正回应用户；
- 检索上下文中的每个片段是否有用；
- 回答与参考答案的语义距离。

因此两套结果不是谁替代谁，而是从不同角度发现问题。

## 同家族偏差

本轮 RAGAS Judge 是 GLM-5.4，同时 GLM-5.4 也是被评测的生成模型之一。

存在同家族偏好风险。

不过本轮 GLM 的 Answer Correctness 反而低于 MiniMax，因此没有出现明显的“自评分更高”现象。但这不能证明 Judge 完全无偏。

正式评测最好：

- 使用第三方 Judge；
- 配置两个不同 Judge 交叉验证；
- 用人工标注校准；
- 报告 Judge 与人工的一致率。

## 遇到的问题

第一次运行时，9 条记录出现：

```text
IncompleteOutputException
```

原因是 RAGAS 结构化输出默认 Token 上限太小，复杂题被截断。

处理方法：

1. 将 Judge `max_tokens` 提高到 4096；
2. 让五个指标独立评分；
3. 每个指标独立重试；
4. 一个指标失败时不再丢弃整条记录；
5. 最终结果记录 `errors=0`。

## 局限

1. 只有 18 道可回答题；
2. 使用虚构知识库；
3. GLM 同时是 Judge 和候选模型；
4. 没有人工标注校准；
5. RAGAS 指标依赖 Judge Prompt、模型版本和 Embedding；
6. 当前没有测试多轮会话和权限过滤；
7. 不能把 RAGAS 分数直接当成业务准确率。

## 下一步

- 使用 MiniMax 或第三个模型做 Judge 交叉验证；
- 人工标注 30～50 条回答；
- 计算 RAGAS 与人工评分的相关性；
- 对 `Answer Relevancy` 的低分题做逐题分析；
- 引入 Reranker；
- 增加真实脱敏业务文档。

## 结论

RAGAS 最适合补充两类判断：

1. 回答是否忠实于检索资料；
2. 回答与标准答案在语义上有多接近。

它不能替代确定性检索指标、引用检查和安全规则。

这次 Hybrid v2 在确定性指标上接近满分，但 RAGAS 仍发现回答相关性只有 `0.77～0.81`、答案正确性只有 `0.87～0.93`，说明语义评测能提供另一层质量信号。
