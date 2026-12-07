# kb-10k：确定性合成语料

由 `agent kb gen` 生成，**不要手工编辑**（重跑会覆盖）：

```powershell
go run ./cmd/agent kb gen --n 10000 --queries 300 --seed 42 --out datasets/kb-10k
```

仓库只提交 **200 行样本**；完整数据由上面的命令生成，并在 `.gitignore` 中忽略：

| 文件 | 是否提交 | 内容 |
| --- | --- | --- |
| `sample.jsonl` | ✅ | `corpus.jsonl` 的前 200 行，用于快速预览字段和格式 |
| `corpus.jsonl` | ❌ | 10,000 篇中文客服/工单文档，字段 `id/title/content/metadata` |
| `queries.jsonl` | ❌ | 300 条带标签查询，字段 `id/text/relevant_ids/filter` |

- 12 个类别、12 个产品、6 个地域、5 个版本、4 种文档模板；
- 每篇有唯一错误码、工单号、日志 ID，保证 exact kNN 有明确答案；
- 208/300 条查询带 `category` 或 `product` metadata filter；
- 语料是合成的，只用于复现实验与索引参数对比，不代表真实业务分布。

生成器实现见 [`internal/kb/corpus.go`](../../internal/kb/corpus.go)。
