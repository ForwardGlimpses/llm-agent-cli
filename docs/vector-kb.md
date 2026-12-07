# 向量库 + Embedding：pgvector 知识库与召回评测（v0.2）

这一版把「向量检索」做成 `agent` 的一个真实子系统，而不是一段 demo：

- PostgreSQL + `pgvector` 建表、批量 upsert、metadata 过滤；
- cosine / L2 两种距离，写入前统一 L2 归一化；
- HNSW（`m` / `ef_construction` / `ef_search`）与 IVFFlat（`lists` / `probes`）；
- 1 万条语料入库，300 条带标签查询，输出 `recall@5`、`MRR@10`、`Hit@5` 和延迟；
- 用参数扫描把 HNSW 的 `recall@5` 从 **0.763** 提到 **0.931**（`ef_search=2 → 32`），完整数据见
  [benchmarks/v0.2-kb-sweep.md](benchmarks/v0.2-kb-sweep.md)；
- 可选注册成 agent 工具 `knowledge_search`，让模型在回答前先查本地知识库。

指标口径先说清楚：本文的 `recall@5` 是 **ANN 结果相对暴力 kNN 的召回**（同一批向量、同一个距离函数），
不是“回答正确率”。`Hit@5` 才是“带标签的源文档是否进入前 5”，用来观察 embedding 本身的语义质量。

---

## 1. 五分钟跑通

要求：Go 1.25+、Docker（或者任意 PostgreSQL 15+ + pgvector 0.7+）。

```powershell
# 1) 启动带 pgvector 的 PostgreSQL
docker run -d --name agent-kb-pg `
  -e POSTGRES_PASSWORD=agentkb -e POSTGRES_DB=agentkb `
  -p 55432:5432 pgvector/pgvector:pg17

$env:KB_DSN = "postgres://postgres:agentkb@127.0.0.1:55432/agentkb?sslmode=disable"

# 2) 生成确定性语料 + 查询（不需要数据库）
go run ./cmd/agent kb gen --n 10000 --queries 300 --out datasets/kb-10k

# 3) 建表（--recreate 会清空 kb_documents / kb_meta）
go run ./cmd/agent kb init --dsn $env:KB_DSN --dim 384 --metric cosine

# 4) 批量 embedding + upsert，并建 HNSW 索引
go run ./cmd/agent kb ingest --dsn $env:KB_DSN `
  --file datasets/kb-10k/corpus.jsonl `
  --embed hash --build-index hnsw --m 16 --ef-construction 64

# 5) 检索
go run ./cmd/agent kb search --dsn $env:KB_DSN `
  "Webhook 回调丢失（API-E5141）的解决步骤是什么？" --top-k 3

# 6) 评测：recall@5 / MRR@10 / Hit@5 / 延迟
go run ./cmd/agent kb eval --dsn $env:KB_DSN `
  --queries datasets/kb-10k/queries.jsonl --k 5 --ef-search 32

# 7) 扫描索引参数，输出 CSV + Markdown
go run ./cmd/agent kb sweep --dsn $env:KB_DSN `
  --queries datasets/kb-10k/queries.jsonl `
  --out docs/benchmarks/v0.2-kb-sweep.csv `
  --markdown docs/benchmarks/v0.2-kb-sweep.md
```

一键脚本：`scripts/kb-demo.ps1`。

检索结果示例：

```text
query: Webhook 回调丢失（API-E5141）的解决步骤是什么？
#1  score=0.5203  distance=0.4797  kb-003865
    对象存储：Webhook 回调丢失（API-E5141）
    metadata: {"category":"API 接入","code":"API-E5141", ...}
    API 接入告警：对象存储 v4.1.3 在华东1触发Webhook 回调丢失，错误码 API-E5141。...
```

### 作为 agent 工具使用

设置 `--kb-dsn`（或环境变量 `KB_DSN`）后，`knowledge_search` 会自动注册：

```powershell
go run ./cmd/agent --kb-dsn $env:KB_DSN --kb-embed hash `
  "Webhook 回调丢失应该怎么排查？"
```

模型会先调用 `knowledge_search`，把返回的 `id/title/content/metadata` 作为工具结果，再组织回答。
embedding provider 默认从 `kb_meta` 里读取，避免“建库用 bge-m3、查询用 OpenAI”这种静默错配。

---

## 2. 表结构、批量 upsert 与模型一致性

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE kb_documents (
    id          text PRIMARY KEY,
    title       text NOT NULL,
    content     text NOT NULL,
    metadata    jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding   vector(384) NOT NULL,   -- 维度在 init 时固定
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX kb_documents_metadata_gin
    ON kb_documents USING gin (metadata jsonb_path_ops);
```

`kb_meta` 存 `dim / metric / normalized / embed_provider / embed_model`。两个约束很重要：

1. **维度固定**：`vector(N)` 的 N 不能悄悄改；`init` 发现已有表是 `vector(384)` 而参数是 1536 会直接报错，要求 `--recreate`。
2. **模型固定**：`Upsert` 前调用 `EnsureEmbedding`，如果表是用 `bge-m3` 建的，就不能再写 `text-embedding-3-small` 的向量。
   混用模型不会报 SQL 错，但向量空间不同，召回会断崖式下降，属于最难排查的线上事故之一。

写入路径（`internal/kb/store.go`）：

```text
JSONL corpus
  → 校验 id / 维度 / 有限值
  → Normalize(L2)
  → BEGIN
  → 每 256 行一个 pgx.Batch：
       INSERT ... ON CONFLICT (id) DO UPDATE ...
  → COMMIT
  → ANALYZE（建 IVFFlat 前必须有数据）
```

`Upsert` 在开事务前完成全部校验，避免“写到一半才发现第 9000 条维度不对”。
`pgx.Batch` 把多条 INSERT 流水线化，1 万条在本地约 0.8–4 秒（含 embedding）。

---

## 3. Embedding 选型

代码通过 OpenAI 兼容的 `POST {base}/embeddings` 访问模型，因此下面三类可以无缝切换：

| 方案 | 维度 | 部署 / 成本 | 中文语义 | 适用场景 |
| --- | ---: | --- | --- | --- |
| `hash`（本项目 `local-hash-v2`） | 384 | 纯 Go，离线，免费 | 词法重叠，不是语义模型 | CI、离线演示、索引参数基准 |
| `bge-m3`（Ollama / vLLM） | 1024 | 本地，模型约 1.2 GB，无 API 费用 | 多语言、中文强，支持长文本 | 数据不出内网、批量离线 |
| `text-embedding-3-small` | 1536（可 `dimensions` 降到 512/1024） | OpenAI API，约 $0.02 / 1M tokens | 强，生态成熟 | 快速上线、无 GPU、数据可出境 |

选型时不要只看“排行榜分数”，至少同时看：

- **语言与领域**：中文客服/工单优先 bge-m3；英文通用可先用 3-small。
- **维度与成本**：维度越高，索引越大、查询越慢。3-small 支持 Matryoshka `dimensions`，可以 512 维先跑通再升。
- **部署边界**：bge-m3 本地部署没有按 token 计费，但 CPU 推理慢；GPU 上 1 万条通常几分钟内完成。
- **一致性**：**入库和查询必须用同一个模型、同一维度、同一归一化方式**。换模型 = 重建表 + 重灌数据。

```powershell
# 本地 bge-m3（需要先安装 Ollama 并 ollama pull bge-m3）
go run ./cmd/agent kb init --dsn $env:KB_DSN --dim 1024 --recreate
go run ./cmd/agent kb ingest --dsn $env:KB_DSN `
  --file datasets/kb-10k/corpus.jsonl `
  --embed ollama --embed-model bge-m3

# OpenAI text-embedding-3-small（1536 维，或 --dim 512 使用降维）
$env:OPENAI_API_KEY = "sk-..."
go run ./cmd/agent kb init --dsn $env:KB_DSN --dim 1536 --recreate
go run ./cmd/agent kb ingest --dsn $env:KB_DSN `
  --file datasets/kb-10k/corpus.jsonl --embed openai --dim 1536
```

> 本次提交的基准使用的是 `hash` 基线：环境里没有 OpenAI Key，也没有预装 Ollama。
> 这是**词法** embedding，不是语义模型；但“HNSW/IVFFlat 参数如何影响 ANN 召回”是索引层问题，
> 同一批向量下结论可迁移。换成 bge-m3 后应重新跑一遍 `kb sweep`，不要直接套用绝对值。

`hash` 也不是随便的随机投影：它对 ASCII token（错误码、工单号、版本号）给更高权重，
对中文 bigram/trigram 做 signed hashing + sub-linear TF + L2 归一化。
在 300 条带标签查询上，`Hit@5` 从 v1 的 0.497 提升到 v2 的 0.873（`ef_search=40`）。

---

## 4. cosine 与 L2：为什么先归一化

pgvector 的运算符：

| 距离 | 运算符 | 索引 opclass | 公式 |
| --- | --- | --- | --- |
| cosine distance | `<=>` | `vector_cosine_ops` | `1 - (a·b)/(‖a‖‖b‖)` |
| L2 / Euclidean | `<->` | `vector_l2_ops` | `‖a-b‖₂` |

本项目在写入前统一做 L2 归一化，因此 `‖a‖=‖b‖=1`，有：

```text
‖a-b‖² = ‖a‖² + ‖b‖² - 2a·b = 2 - 2cos(a,b)
```

也就是说，**对单位向量，L2 和 cosine 的排序完全一致**，只差一个单调变换。
`internal/kb/normalize_test.go` 直接验证了 `l2 ≈ sqrt(2-2cos)`。

为什么仍然默认 cosine？

- embedding 模型输出的模长不稳定，L2 会被“向量长短”影响；归一化后 cosine 只看向量方向。
- cosine 不需要开根号，距离范围固定在 `[0,2]`，阈值更好解释。
- 归一化后 `<=>` 实际就是 `1 - dot`，和很多向量库的 inner product 口径一致。

索引的 opclass 必须和 `ORDER BY` 的运算符匹配，否则 PostgreSQL 不会用这个索引：

```sql
CREATE INDEX ... USING hnsw (embedding vector_cosine_ops);  -- 配 <=>
CREATE INDEX ... USING hnsw (embedding vector_l2_ops);      -- 配 <->
```

`kb init --metric l2` 会建 L2 表；同一张表不要中途改 metric，索引和查询会对不上。

---

## 5. HNSW 与 IVFFlat 的参数

### 5.1 HNSW

```sql
CREATE INDEX kb_documents_embedding_idx
ON kb_documents USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

| 参数 | 作用 | 调大后的影响 | 经验值 |
| --- | --- | --- | --- |
| `m` | 每个节点的邻居数 | 召回↑、索引更大、建索引更慢 | 16（通用）；32 追高召回 |
| `ef_construction` | 建图时的候选队列 | 图质量↑、建索引更慢 | 64；128 更稳 |
| `ef_search` | 查询时的候选队列 | 召回↑、尾延迟↑ | 从 32–64 起调，通常 ≥ k |

实测（1 万条 × 384 维，`m=16, ef_construction=64`）：

| `ef_search` | recall@5 | MRR@10 | Hit@5 | p50 | p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.763 | 0.770 | 0.720 | 7.07 ms | 12.33 ms |
| 8 | 0.883 | 0.863 | 0.813 | 5.30 ms | 9.24 ms |
| 16 | 0.911 | 0.910 | 0.847 | 5.54 ms | 8.62 ms |
| **32** | **0.931** | **0.930** | **0.870** | 5.07 ms | 8.15 ms |
| 64 | 0.947 | 0.947 | 0.870 | 6.28 ms | 8.91 ms |
| 128 | 1.000 | 1.000 | 0.900 | 7.21 ms | 26.21 ms |

这就是“从 0.7 提到 0.9 以上”的那组数据：**0.763 → 0.931**，代价主要是 p95 尾延迟和少量 CPU。
HNSW 建图有随机层分配，重复建索引通常有 ±0.5–1pp 波动；同仓库的干净验收跑也得到 0.762 → 0.927，结论一致。

`m` 和 `ef_construction` 的消融（都在 `ef_search=32` / `16` 下）：

| 构建 | recall@5 | MRR@10 | 建索引 | 索引大小 |
| --- | ---: | ---: | ---: | ---: |
| m=8, efc=64 | 0.902 | 0.897 | 2.25 s | 19.5 MB |
| m=16, efc=64 | 0.931 | 0.930 | 2.86 s | 19.5 MB |
| m=32, efc=64 | 0.955 | 0.960 | 5.98 s | 20.2 MB |
| m=16, efc=32 | 0.886 | 0.897 | 1.92 s | 19.5 MB |
| m=16, efc=128 | 0.940 | 0.947 | 4.62 s | 19.5 MB |

结论：

- `ef_search` 是**运行时**旋钮，优先调它；
- `m` 是召回上限的主要来源，但建索引时间近似线性增长；
- `ef_construction` 从 32→128 有约 +5pp 召回，但建索引时间翻倍；
- 10k 规模下 HNSW 索引约 19.5 MB（384 维），内存和磁盘都能接受。

### 5.2 IVFFlat

```sql
CREATE INDEX kb_documents_embedding_idx
ON kb_documents USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 128);
```

| 参数 | 作用 | 说明 |
| --- | --- | --- |
| `lists` | 聚类中心数量 | 必须**先有数据再建索引**；太少 → 每个桶太大，太多 → 每个桶训练样本不足 |
| `probes` | 查询扫描的桶数 | 查询时设置；越大召回越高、延迟越高 |

实测（1 万条）：

| `lists` | `probes=1` | `probes=8` | `probes=16` | `probes=32` |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.837 | 0.916 | 1.000 | 1.000 |
| 128 | 0.818 | 0.909 | 0.924 | 1.000 |
| 256 | 0.775 | 0.900 | 0.913 | 0.930 |

结论：

- `lists` 不是越大越好。10k 行时，`lists=256` + `probes=1` 反而比 `lists=64` 差，因为每次只扫 1/256 的桶。
- `lists` 的常用起点：`rows/1000`（1 万行 → 10）或 `sqrt(rows)`（→ 100）。本数据 64–128 更合适。
- IVFFlat 建索引比 HNSW 快一个数量级（0.7–1.4 s），但召回对 `probes` 更敏感，适合写入频繁、可接受重建的场景。
- 数据持续增长后，IVFFlat 的聚类会老化，需要定期 `REINDEX`；HNSW 增量插入更友好。

### 5.3 精确扫描

不建索引时，`ORDER BY embedding <=> $1 LIMIT k` 会走顺序扫描，10k × 384 维在本机约 **10.9 ms p50**。
它是对照组：`recall@5 = 1.0` 是定义，不是“模型效果好”。

---

## 6. 评测方法

语料是**确定性合成**的中文客服/工单数据（`kb gen --seed 42`）：

- 12 个类别（账号、支付、订单、备份、API、运维、性能、安全、计费、移动端、搜索、故障）；
- 12 个产品 × 6 个地域 × 5 个版本 × 12 类问题模板；
- 每篇包含唯一错误码 / 工单号 / 日志 ID，保证 exact kNN 有明确答案；
- 10,000 篇文档，300 条查询，其中 208 条带 metadata filter（category 或 product）。

评测流程（`internal/kb/eval.go`）：

1. 用同一个 embedder 把 300 条 query 编码；
2. 对每条 query 做**精确 kNN**：`SET LOCAL enable_indexscan=off / enable_bitmapscan=off / enable_indexonlyscan=off`，顺序扫描取 top-10；
3. 建目标索引，设置 `hnsw.ef_search` 或 `ivfflat.probes`；
4. 跑 ANN top-10，计时；
5. 计算：
   - `recall@5 = |ANN_5 ∩ exact_5| / 5`，对 300 条取平均；
   - `MRR@10 = mean(1 / rank(exact_top1))`，找不到记 0；
   - `Hit@5 = 源文档是否在 ANN top-5`（仅用于有标签查询）；
   - p50 / p95 为单条 query 的端到端耗时。

为什么要两套指标？

- `recall@5` 衡量**索引近似误差**，与 embedding 好坏无关；调索引参数看它。
- `Hit@5` 衡量**语义/词法质量**，换 embedding 模型看它。
- 只看 `Hit@5` 会把“索引没扫到”误判成“模型不行”；只看 `recall@5` 又会忽略“向量本身就不对”。

---

## 7. 结果与解读

完整 54 行扫描数据：[v0.2-kb-sweep.md](benchmarks/v0.2-kb-sweep.md) · [CSV](benchmarks/v0.2-kb-sweep.csv)。
环境与复现细节：[v0.2-kb-eval.md](benchmarks/v0.2-kb-eval.md)。

核心结论：

1. **先把 `ef_search` 从 2 提到 32**：`recall@5` 0.763 → 0.931（+16.8pp），p95 从 12.3 ms 到 8.2 ms（本机噪声内），
   这是性价比最高的一步。
2. **要继续冲 0.95+**：把 `ef_search` 提到 64（0.947），或把 `m` 从 16 提到 32（0.955），
   代价是建索引时间 2.9 s → 6.0 s、p95 尾延迟变差。
3. **`ef_construction` 是建库时的一次性成本**：32→128 在 `ef=16` 下带来 0.886→0.940，
   但建索引 1.9 s→4.6 s；离线可接受，在线重建要评估窗口。
4. **IVFFlat 适合快速重建**：`lists=128, probes=8` 达到 0.909；`probes=32` 达到 1.0，
   但 p95 跳到 28 ms。10k 规模优先 HNSW；百万级再认真比较两者。
5. **延迟要端到端看**：`EXPLAIN ANALYZE` 里 HNSW Index Scan 只有约 1.6 ms，
   而 CLI p50 约 5–7 ms，差额来自 pgx 的 `BEGIN/SET/COMMIT`、取回 title/content/metadata 和 Windows Docker 网络。
   优化方向：只取 id+distance 再二次取正文、复用连接、把 `ef_search` 放到连接级配置。

---

## 8. Metadata 过滤

`--filter key=value` 会转成 JSONB containment：

```sql
SELECT id, title, content, metadata, embedding <=> $1 AS distance
FROM kb_documents
WHERE metadata @> '{"category":"API 接入"}'::jsonb
ORDER BY embedding <=> $1
LIMIT 5;
```

`metadata` 上建了 `GIN (metadata jsonb_path_ops)`，适合 `@>`。注意：

- `year=2024` 会被解析成 JSON number；`"2024"` 是字符串，`@>` 不匹配。CLI 会自动把数字/布尔转成对应 JSON 类型。
- 过滤和 ANN 是两件事：PostgreSQL 可能选择“HNSW 扫描 + Filter”，也可能选择“GIN 先过滤 + 精确排序”。
  本数据中 `category` 过滤的计划是 HNSW Index Scan + `Filter: metadata @> ...`，执行约 1.05 ms。
- 过滤条件很宽时，HNSW 可能扫很多候选才凑够 k 条；pgvector 0.8 的
  `hnsw.iterative_scan = relaxed_order`（本项目的 `--iterative-scan`）会继续扫描，降低“过滤后召回骤降”。
- 过滤条件很窄时，GIN + 精确排序可能更快；不要迷信“有向量索引就一定走 ANN”。

208 条带 filter 的查询（HNSW `ef_search=16`）：

```text
recall@5: 1.0000
MRR@10  : 1.0000
Hit@5   : 0.9327
ANN     : p50 12.21ms · p95 15.02ms
exact   : p50 14.66ms · p95 17.67ms
```

---

## 9. 复现

```powershell
# 完整流程（会重建表并重灌 1 万条）
powershell -ExecutionPolicy Bypass -File .\scripts\kb-demo.ps1 -Recreate
```

或者只重跑评测/扫描：

```powershell
go run ./cmd/agent kb eval --dsn $env:KB_DSN `
  --queries datasets/kb-10k/queries.jsonl --k 5 --ef-search 32

go run ./cmd/agent kb sweep --dsn $env:KB_DSN `
  --queries datasets/kb-10k/queries.jsonl --full `
  --out docs/benchmarks/v0.2-kb-sweep.csv `
  --markdown docs/benchmarks/v0.2-kb-sweep.md
```

测试：

```powershell
go test ./... -count=1
go vet ./...

# 真实数据库集成测试（会 drop kb_* 表，务必用一次性库）
$env:KB_TEST_DSN = "postgres://postgres:agentkb@127.0.0.1:55432/agentkb_test?sslmode=disable"
go test ./internal/kb -run TestStoreIntegration -v
```

---

## 10. 已知限制与下一步

- 语料是合成的，模板化程度高；真实工单的分布更偏长尾，`Hit@5` 会不同。
- 基准用 `hash` 词法 embedding，不是 bge-m3 / 3-small 的语义质量；索引参数结论可迁移，绝对值不可直接套。
- 单机、单进程、无并发压测；p50 包含 CLI 事务开销，不是纯索引延迟。
- 没有 reranker、混合检索（BM25 + 向量）、量化和分区；生产上通常需要：
  1. 向量召回 top-50；
  2. BM25/关键词召回 top-50；
  3. RRF 融合 + cross-encoder rerank；
  4. 只把 top-5 喂给模型。
- `knowledge_search` 目前只返回原文，没有做父文档扩展、去重和权限过滤；生产上 metadata 里应带
  `tenant_id` / `acl`，并在 SQL 里强制过滤，不能只靠 prompt。

---

## 11. 面试可以怎么讲

1. **cosine 和 L2 的区别？为什么要归一化？**
   cosine 只看方向，L2 看绝对距离；embedding 模长不稳定，不归一化时 L2 会被模长主导。
   单位向量下 `‖a-b‖² = 2 - 2cos`，排序等价；本项目统一归一化，默认 cosine。

2. **HNSW 的 `m`、`ef_construction`、`ef_search` 分别是什么？**
   `m` 是每层邻居数（图容量），`ef_construction` 是建图候选队列，`ef_search` 是查询候选队列。
   前者影响索引质量和体积，后者影响运行时召回/延迟。

3. **IVFFlat 的 `lists` 和 `probes` 怎么选？**
   `lists` 是聚类桶数，必须数据就绪后建；`probes` 是查询扫几个桶。
   10k 行 `lists` 64–128 起步，`probes` 从 1 逐步加到召回达标；`lists` 过大会让 `probes=1` 召回变差。

4. **怎么把 recall 从 0.7 提到 0.9？**
   先固定 embedding 和 ground truth，扫 `ef_search`；本数据 `ef=2→32` 就从 0.763 到 0.931。
   还不够再调 `m`/`ef_construction`，最后才考虑换索引类型或加 reranker。

5. **recall@5 怎么算？为什么要暴力 ground truth？**
   `|ANN_5 ∩ exact_5| / 5`；exact 用关闭 index scan 的顺序扫描得到。
   没有 ground truth 就无法区分“索引漏召回”和“向量本身不相似”。

6. **metadata 过滤为什么会掉召回？**
   先 ANN 后过滤会把候选删掉，凑不够 k；用 `iterative_scan` 继续扫，或对高选择性条件走 GIN 先过滤。
   过滤字段建 GIN，查询用 `@>`，注意 JSON 类型（数字 vs 字符串）。

7. **bge-m3 和 text-embedding-3-small 怎么选？**
   数据不出内网/中文长文本 → bge-m3 本地；要开箱即用、无 GPU、可出境 → 3-small。
   无论选哪个，入库和查询必须同模型同维度；换模型必须重建。

8. **批量 upsert 怎么做？**
   `INSERT ... ON CONFLICT (id) DO UPDATE` + `pgx.Batch`，单事务分批；先校验再写，失败可回滚。
   10k 条本地约 1 秒（不含 embedding）。

9. **为什么 ANN 延迟没有随 `ef_search` 明显上升？**
   10k 规模下索引扫描只占几毫秒，CLI 的事务/网络/取正文是常数项；看 p95 和 `EXPLAIN ANALYZE` 更真实。
   上百万条后，`ef_search` 的 CPU 成本才会成为主项。

10. **如果线上召回突然下降，怎么排查？**
    先看 embedding 模型/维度是否被换过，再看索引是否在数据灌入前建（IVFFlat）、`probes/ef_search` 是否被改、
    过滤条件是否变宽/变窄、`ANALYZE` 是否跑过；最后对比 exact top-k 和 ANN top-k 定位是索引还是模型问题。
