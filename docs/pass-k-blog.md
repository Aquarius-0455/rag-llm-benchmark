# RAG 能答对一次，不代表能稳定答对：Pass@3 / Pass^3 实测

> 前三版分别完成了 BM25、Hybrid Search 和 RAGAS 语义评测。本文固定 Hybrid 检索结果，对同一道题重复生成 3 次，观察模型是否能够稳定得到可接受答案。

项目地址：

https://github.com/Aquarius-0455/rag-llm-benchmark

## 为什么单次通过率不够

之前的 Hybrid v2 每道题只运行一次：

```text
23 题 × 2 模型 = 46 个回答
```

结果是 GLM 和 MiniMax 全部通过。

但生产系统更关心另一个问题：

> 同一道题连续运行多次，是否每次都能正确回答？

模型服务、采样、网络和输出格式都可能偶发变化。因此需要重复运行测试。

## Pass@K 和 Pass^K

同一道题运行 3 次，结果为：

```text
成功、成功、失败
```

则：

```text
Pass@3 = 成功（至少成功一次）
Pass^3 = 失败（不是每次成功）
```

### Pass@K

定义：

```text
K 次中至少有 1 次成功
```

适合：

- 代码生成；
- 多候选生成；
- 探索型任务；
- 人工会从多个候选中筛选。

### Pass^K

定义：

```text
K 次全部成功
```

适合：

- 企业问答；
- RAG；
- 结构化输出；
- 安全拒答；
- Agent 工具调用；
- 生产环境稳定性。

本文同时报告两者。

## 本次测试设计

本轮固定 Hybrid 检索结果，只重复生成：

```text
23 道困难题
× 2 个模型
× 3 次生成
= 138 次模型调用
```

每次生成使用相同的：

- 问题；
- Top-4 检索上下文；
- System Prompt；
- `temperature=0`；
- 输出 JSON 约束。

这样可以把模型生成稳定性与检索波动分开。

### 为什么先固定检索

Hybrid 检索目前高度确定：

- 文档没有变化；
- Embedding 相同；
- pgvector 查询相同；
- BM25 相同；
- RRF 参数相同。

先固定检索，可以直接观察 LLM 生成是否偶发失败。

完整端到端 RAG 稳定性可以在下一阶段实施：每次重新 Embedding、检索和生成。

## 实现方式

Hybrid 脚本新增：

```powershell
--repeat-k 3
```

每条结果记录 `repeat_index`：

```json
{
  "question_id": "rag-h001",
  "model_label": "GLM-5.4",
  "repeat_index": 0,
  "end_to_end_pass": true
}
```

之后按以下键分组：

```text
(model_label, question_id)
```

计算：

```python
successes = sum(end_to_end_pass)
pass_at_3 = successes > 0
pass_pow_3 = successes == 3
```

## 安装和运行

本版复用前两版的依赖：

```powershell
cd C:\Users\limin.cao\Desktop\rag-llm-benchmark
pip install -r requirements.txt
```

确保 `.env` 和 `.env.pg` 已经配置 GLM、MiniMax 和 pgvector。

运行 K=3：

```powershell
python scripts\hybrid_benchmark.py `
  --repeat-k 3 `
  --concurrency 2 `
  --output-dir reports\stability-v4
```

输出：

```text
reports/stability-v4/
├── hybrid-results-*.json
├── repeat-tasks.csv
├── summary.json
└── summary.md
```

## 结果

### 总体指标

| 模型 | 尝试通过率 | Pass@3 | Pass^3 | 偶发失败题 | 平均成功次数 | P95 |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.4 | 100% | 100% | 100% | 0 | 3.00 | 3408 ms |
| MiniMax-M4 | 100% | 100% | 100% | 0 | 3.00 | 3347 ms |

其他结果：

| 指标 | GLM-5.4 | MiniMax-M4 |
|---|---:|---:|
| 调用次数 | 69 | 69 |
| 接口错误 | 0 | 0 |
| 可回答题 | 100% | 100% |
| 无答案拒答 | 100% | 100% |
| Fact Score | 100% | 100% |
| Citation Precision | 100% | 100% |
| Citation Recall | 100% | 100% |
| Total Tokens | 24,236 | 37,128 |

## 结果分析

### Pass@3

两个模型均为 100%。

这说明每道题至少有一次正确回答。

### Pass^3

两个模型均为 100%。

这说明当前 23 道题中，没有出现“至少成功一次，但未能连续三次成功”的任务。

### 偶发失败

本轮偶发失败题为 0：

```text
Pass@3 = 100%
Pass^3 = 100%
Pass@3 - Pass^3 = 0
```

因此当前数据没有观察到题级不稳定。

### 延迟与 Token

MiniMax 的 P95 略低一些，但它的总 Token 明显更高：

```text
GLM:     24,236 tokens
MiniMax: 37,128 tokens
```

MiniMax 使用 6.5 秒请求间隔，因此完整运行的墙钟时间远长于报告中的模型请求延迟。

## 为什么全部通过仍需谨慎

这次 Pass^3=100% 不代表生产稳定性一定高。

原因是：

1. 只有 23 道题；
2. 只有 3 次重复；
3. 使用 `temperature=0`；
4. 检索上下文固定；
5. 知识库只有 16 篇；
6. 评分规则是确定性规则；
7. 没有多轮对话和权限变化；
8. 没有覆盖更高并发和长上下文。

因此更准确的结论是：

> 在当前虚构知识库、固定检索和 `temperature=0` 条件下，两个模型连续 3 次生成均保持稳定。

不能说：

> 两个模型在生产环境中永远不会偶发失败。

## 和前面指标的关系

| 指标 | 主要问题 |
|---|---|
| Hit@K、MRR、nDCG | 正确资料有没有找到，排得好不好 |
| Fact/Citation/Refusal | 单次回答是否正确、引用和拒答是否合规 |
| RAGAS | 回答是否忠实、切题、语义接近参考答案 |
| Pass@K / Pass^K | 重复运行能否持续成功 |

因此四篇博客分别覆盖：

```text
第一篇：基础 RAG 流水线
第二篇：Hybrid 检索
第三篇：语义质量
第四篇：重复运行稳定性
```

## 下一步

可以继续：

- K=5 或 K=10；
- 每次重新检索的端到端 Pass^K；
- 使用生产温度运行；
- 重复 RAGAS Judge，测量 Judge 稳定性；
- Bootstrap 置信区间；
- 更大、更困难的私有测试集。

## 结论

本轮最核心的思想是：

> **一次答对说明模型具备能力；每次都能答对，才说明系统具备可靠性。**

在当前测试条件下，GLM 和 MiniMax 的 Pass@3 与 Pass^3 都是 100%；但小样本、固定检索和低温度仍限制了结论范围。
