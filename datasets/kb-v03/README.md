# kb-v03：v0.3 长文档语料

由 `kb gen --profile long` 生成，用于验证切片、混合检索、重排与 RAG 引用。
**不要手工编辑**；重跑会覆盖。

```powershell
go run ./cmd/agent kb gen --n 10000 --queries 300 --gold 40 `
  --profile long --seed 42 --out datasets/kb-v03
```

| 文件 | 是否提交 | 内容 |
| --- | --- | --- |
| `sample.jsonl` | ✅ | 前 200 篇长文档，便于查看字段与切片效果（约 3 KB/篇） |
| `gold.jsonl` | ✅ | 40 条自动生成评测金标：30 条可答 + 10 条不可答 |
| `gold-hard.jsonl` | ✅ | 25 条手写金标：20 条口语化改写 + 5 条难负样本 |
| `queries-paraphrase.jsonl` | ✅ | 15 条完全不带错误码/工单号的改写查询 |
| `corpus.jsonl` | ❌ | 10,000 篇长文档（约 31 MB，已在 `.gitignore` 忽略） |
| `queries.jsonl` | ❌ | 300 条检索查询（已在 `.gitignore` 忽略） |

长文档每篇约 1,000–1,200 字符，包含影响范围、时间线、排查、根因、处置、验证、回滚、
预防、容量与沟通记录；这样 `--chunk 256 / 512 / 1024` 才会产生不同数量的切片。

生成器实现见 [`internal/kb/corpus.go`](../../internal/kb/corpus.go)。
