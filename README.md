# agent — 一个把 LLM API 细节写清楚的 Go CLI

一个终端 Agent，用官方 [`openai/openai-go`](https://github.com/openai/openai-go) SDK 直接实现：

- OpenAI 兼容协议（DeepSeek 直接可用），SSE 流式输出；
- 完整的 tool calling 循环（`tool_calls` → 本地执行 → `tool` 消息回填 → 二次请求）；
- 结构化输出（JSON Schema 校验 + 把错误喂回模型重试）；
- pgvector 知识库：embedding、批量 upsert、HNSW/IVFFlat、metadata 过滤，以及 recall@5/MRR 评测；
- v0.3 RAG：切片、`pg_trgm` 混合召回 + RRF、轻量重排、`[n]` 引用校验、低分拒答；
- 指数退避 + 限流重试、`Retry-After`、请求/轮次超时、`context` 取消；
- 每轮 token 与费用估算；
- 断网/401/429/5xx 等错误的中文可操作提示。

没有 LangChain 类封装：请求、流、循环、重试都在仓库里，方便讲清楚每一层。

## 目录

```
agent/
├── cmd/
│   ├── agent/                  # CLI：参数、REPL、流式渲染、Ctrl+C
│   ├── agentsrv/               # v0.4 HTTP/SSE 服务端、指标、pprof
│   ├── loadgen/                # v0.4 固定并发压测工具
│   └── mockllm/                # 本地 OpenAI 兼容 SSE 服务（演示/联调）
├── internal/
│   ├── llm/                    # SDK 包装：流式累积、重试、错误分类
│   ├── agent/                  # 工具调用循环、结构化输出修复
│   ├── tools/                  # 工具注册表 + 时间/计算器/读文件
│   ├── schema/                 # JSON Schema 子集校验 + JSON 提取
│   ├── usage/                  # token 汇总、价格表、费用估算
│   ├── kb/                     # pgvector 知识库：切片、混合检索、eval/sweep
│   ├── rag/                    # 编号上下文、引用校验、回填重试、低分拒答
│   └── version/                # 版本元数据（构建时 ldflags 注入）
├── datasets/kb-10k/            # v0.2 200 行语料样本
├── datasets/kb-v03/            # v0.3 长文档样本 + 40 条生成金标
├── schema/person.schema.json   # 结构化输出示例
├── scripts/demo.ps1            # 一键本地演示
├── scripts/kb-demo.ps1         # 一键跑通向量库与参数扫描
├── scripts/rag-demo.ps1        # v0.3 RAG 演示
├── scripts/embed_server.py     # 本地 FastEmbed /v1/embeddings（无 Key）
├── scripts/embed_server_onnx.py # bge-m3 ONNX /v1/embeddings（无 PyTorch）
├── scripts/v04-demo.ps1        # v0.4 三分钟录屏脚本
├── docs/benchmarks/v0.4-loadtest.md # v0.4 QPS/限流/池/火焰图报告
├── docs/vector-kb.md           # 向量库/索引参数/评测方法
├── docs/v0.3-rag.md            # 切片、RRF、重排、引用与拒答设计
├── docs/benchmarks/            # v0.2/v0.3 实测数据
├── docs/releasing.md           # 分支模型与发版流程
├── CHANGELOG.md
├── .github/workflows/ci.yml
├── .env.example
└── go.mod
```

## 快速开始

要求 Go 1.25+。

```powershell
# PowerShell
$env:DEEPSEEK_API_KEY = "sk-..."
go run ./cmd/agent "用一句话解释 SSE 流式输出"
```

```bash
# Bash
export DEEPSEEK_API_KEY="sk-..."
go run ./cmd/agent "用一句话解释 SSE 流式输出"
```

默认请求 `https://api.deepseek.com`、模型 `deepseek-chat`。也可以用 `--base-url` 接 OpenAI、vLLM、Ollama、OneAPI 等任何 OpenAI 兼容服务。

### 不花钱、断网也能跑：本地 mock

`cmd/mockllm` 是一个假模型服务，但严格按 SSE 协议输出，并且**故意把 tool call 的 arguments 切成 3 段**发送，用来演示流式拼接。

```powershell
# 终端 A
go run ./cmd/mockllm

# 终端 B
go run ./cmd/agent --base-url http://127.0.0.1:18080/v1 --api-key mock "现在几点？"
```

或者直接：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\demo.ps1
```

### 向量知识库（v0.2）

需要一个带 [pgvector](https://github.com/pgvector/pgvector) 的 PostgreSQL：

```powershell
docker run -d --name agent-kb-pg `
  -e POSTGRES_PASSWORD=agentkb -e POSTGRES_DB=agentkb `
  -p 55432:5432 pgvector/pgvector:pg17
$env:KB_DSN = "postgres://postgres:agentkb@127.0.0.1:55432/agentkb?sslmode=disable"

# 1 万条合成语料 + 300 条带标签查询
go run ./cmd/agent kb gen --n 10000 --queries 300 --out datasets/kb-10k
go run ./cmd/agent kb init --dsn $env:KB_DSN --dim 384 --metric cosine
go run ./cmd/agent kb ingest --dsn $env:KB_DSN `
  --file datasets/kb-10k/corpus.jsonl --embed hash --build-index hnsw

# 检索 / 评测 / 参数扫描
go run ./cmd/agent kb search --dsn $env:KB_DSN "Webhook 回调丢失怎么排查" --top-k 3
go run ./cmd/agent kb eval --dsn $env:KB_DSN `
  --queries datasets/kb-10k/queries.jsonl --k 5 --ef-search 32
go run ./cmd/agent kb sweep --dsn $env:KB_DSN `
  --queries datasets/kb-10k/queries.jsonl `
  --out docs/benchmarks/v0.2-kb-sweep.csv
```

仓库只提交 `datasets/kb-10k/sample.jsonl`（200 行样本）；上面的 `kb gen` 会生成完整的
`corpus.jsonl` / `queries.jsonl`，这两个文件已在 `.gitignore` 中忽略，避免把 5.8 MB 的生成数据提交进 git。

或者一键：`powershell -ExecutionPolicy Bypass -File .\scripts\kb-demo.ps1 -Recreate`。

1 万条 × 384 维的实测（详见 [docs/benchmarks/v0.2-kb-eval.md](docs/benchmarks/v0.2-kb-eval.md)）：

| 配置 | recall@5 | MRR@10 | p50 |
| --- | ---: | ---: | ---: |
| HNSW `m=16, ef_construction=64, ef_search=2` | 0.763 | 0.770 | 7.07 ms |
| HNSW 同构建，`ef_search=32` | **0.931** | **0.930** | 5.07 ms |
| HNSW 同构建，`ef_search=64` | 0.947 | 0.947 | 6.28 ms |
| IVFFlat `lists=128, probes=8` | 0.909 | 0.923 | 5.89 ms |
| 顺序扫描（精确） | 1.000 | 1.000 | 10.91 ms |

`recall@5` 是 ANN 相对暴力 kNN 的召回，不是回答正确率。索引参数、归一化、embedding 选型与
metadata 过滤的完整说明见 **[docs/vector-kb.md](docs/vector-kb.md)**。

设置 `--kb-dsn`（或 `KB_DSN`）后，agent 会自动注册 `knowledge_search` 工具：

```powershell
go run ./cmd/agent --kb-dsn $env:KB_DSN --kb-embed hash "Webhook 回调丢失应该怎么排查？"
```

支持 `hash`（离线词法基线）、`openai`（text-embedding-3-small）和 `ollama`（本地 bge-m3）三种
embedding provider；入库和查询必须使用同一个模型与维度，混用会被 `kb_meta` 检查拒绝。

### RAG 闭环（v0.3）

v0.3 把“向量检索”升级成“带引用、能拒答”的 RAG：

- **切片**：`doc_id / chunk_index` 两列，`--chunk 512 --overlap 64` 默认切片，`--chunk 0` 保留整篇旧行为；
- **混合**：HNSW 向量召回 + `pg_trgm` 标题词法召回，RRF（k=60）融合 50 条候选；
- **重排**：向量相似度为主的轻量重排，输出 top-5；
- **引用**：`internal/rag` 把上下文编号为 `[1]..[n]`，程序校验越界引用，失败回填重试，仍失败走兜底；
- **拒答**：top score 低于阈值直接拒答，负样本不应强行生成；
- **生成评测**：40 条自动金标 + 25 条手写金标（20 条口语化改写 + 5 条难负样本），
  输出引用有效率、覆盖率、Gold 命中、拒答率。

```powershell
go run ./cmd/agent kb gen --n 10000 --queries 300 --gold 40 `
  --profile long --seed 42 --out datasets/kb-v03

go run ./cmd/agent kb init --dsn $env:KB_DSN --recreate --dim 384
go run ./cmd/agent kb ingest --dsn $env:KB_DSN `
  --file datasets/kb-v03/corpus.jsonl --embed hash `
  --chunk 512 --overlap 64 --build-index hnsw

go run ./cmd/agent kb eval --dsn $env:KB_DSN `
  --queries datasets/kb-v03/queries.jsonl --k 5 --ef-search 128 --mode hybrid_rerank

go run ./cmd/agent kb eval --dsn $env:KB_DSN --answer `
  --gold datasets/kb-v03/gold.jsonl --answer-mode extractive `
  --ef-search 128 --min-score 0.24

# 用户入口：带 [n] 引用与 doc_id 来源的回答
go run ./cmd/agent kb ask --dsn $env:KB_DSN `
  "用户付完钱订单状态没变，PAY-E9115 怎么处理？"
```

实测（详见 [docs/benchmarks/v0.3-retrieval.md](docs/benchmarks/v0.3-retrieval.md)）：

| 策略 | recall@5 | Hit@5 | 检索 p95 | 重排 p95 |
| --- | ---: | ---: | ---: | ---: |
| vector | 0.9393 | 0.9400 | 29.40 ms | — |
| hybrid（RRF） | 0.7240 | 0.9633 | 42.79 ms | 3.07 ms |
| **hybrid + rerank** | **0.9313** | **0.9967** | **49.72 ms** | **0.67 ms** |

生成质量（extractive，离线可复现，自动/手写两组）：引用有效率 **100% / 100%**、
覆盖率 **100% / 100%**、Gold 命中 **100% / 100%**、负样本拒答 **10/10 与 5/5**。
设计见 [docs/v0.3-rag.md](docs/v0.3-rag.md)。

无错误码改写查询（15 条，`queries-paraphrase.jsonl`）：hash `Hit@5 = 0/15`，
bge-small-zh `Hit@5 = 2/15`。去掉唯一错误码后，词法基线失效、语义模型反超，
但 2/15 也说明 bge-small 不足以支撑强语义结论，bge-m3 仍需补。

> LLM 生成模式未验证：OpenAI Key 无额度、无 DeepSeek Key；当前生成表是 extractive 规则生成，
> 不能对外称为“LLM 回答质量”。

四张 v0.3 基准表：

- [检索策略：vector / hybrid / hybrid+rerank](docs/benchmarks/v0.3-retrieval.md)
- [切片：0 / 256 / 512 / 1024](docs/benchmarks/v0.3-chunking.md)
- [生成质量：引用/覆盖/Gold/拒答](docs/benchmarks/v0.3-generation.md)
- [Embedding：hash vs 本地神经模型](docs/benchmarks/v0.3-embedding.md)

## v0.4 HTTP 服务端

`cmd/agentsrv` 把 agent 循环暴露为 SSE 服务；`cmd/loadgen` 和 `cmd/mockllm -delay` 用于压测。

```powershell
# terminal A: deterministic model
go run ./cmd/mockllm -addr 127.0.0.1:18080 -delay 10ms

# terminal B: service (8 concurrent /v1/chat)
go run ./cmd/agentsrv -addr 127.0.0.1:8080 `
  -base-url http://127.0.0.1:18080/v1 -api-key mock -model mock `
  -max-concurrency 8

# stream
[IO.File]::WriteAllText((Join-Path (Get-Location) '.demo-request.json'), '{"message":"你好"}', [Text.UTF8Encoding]::new($false))
curl.exe -N -X POST http://127.0.0.1:8080/v1/chat `
  -H "Content-Type: application/json" `
  --data-binary "@.demo-request.json"
Remove-Item .demo-request.json

# metrics / pprof
curl.exe http://127.0.0.1:8080/metrics
curl.exe -o cpu.pprof "http://127.0.0.1:8080/debug/pprof/profile?seconds=30"

# load
go run ./cmd/loadgen -url http://127.0.0.1:8080/v1/chat -n 2000 -c 50
```

实测（12C/16T i5-12500H，16 GB，mock 10ms/chunk）：

- `-turn-timeout` 默认 2m；HTTP 工具白名单只有 `get_current_time`、`calculator`，不暴露 `read_file`；
- `/metrics` 额外提供 `accepted_total`、`tool_calls_total`；
- 限流口径拆成“突发拒绝”和“c=8 闭环”，不再用单一数字混报。

| 场景 | 成功 QPS | P50 | P95 | 429 |
| --- | ---: | ---: | ---: | ---: |
| 无限流 | 383.0 | 129 ms | 134 ms | 0% |
| 突发拒绝（c=50，limit 8） | —（8 accepted / 1992 rejected） | — | — | 99.6% |
| c=8 闭环（limit 8） | **62.6** | 127 ms | 130 ms | 0% |
| pgxpool 10 | 363.4 | 132 ms | 155 ms | 0% |
| pgxpool 50 | 376.5 | 129 ms | 135 ms | 0% |

30 秒 CPU profile 的 45.2% 落在 `runtime.cgocall` / `internal/poll.execIO`，是等待 mockllm 的 SSE I/O，
不是 JSON；完整报告和火焰图见 [v0.4-loadtest.md](docs/benchmarks/v0.4-loadtest.md) 与
[v0.4-cpu.svg](docs/benchmarks/v0.4-cpu.svg)。

### Docker Compose

```powershell
docker compose up --build -d
curl.exe http://127.0.0.1:8080/healthz
```

本机 Docker Hub 拉 `golang` 镜像不稳定时，用预编译本地镜像：

```powershell
powershell -File scripts/build-linux.ps1
docker compose -f docker-compose.local.yml up --build -d
```

### 3 分钟录屏

按 [scripts/v04-demo.ps1](scripts/v04-demo.ps1) 的顺序录：

1. `/healthz`；
2. 提问并看到逐字 SSE；
3. `/metrics` 计数增长；
4. 突发拒绝：c=50 打 limit 8，看到 429；
5. c=8 闭环：跑出 62.6 QPS / 127ms P50；再重启无限流跑基线。

## 演示

### 1. 流式输出 + token/费用

```text
$ go run ./cmd/agent --base-url http://127.0.0.1:18080/v1 --api-key mock --no-tools 你好
我是本地 mock 模型（没有真实智能）。你刚才说："你好"。

这个服务用于演示 SSE 流式输出、tool calling、重试与 token 统计。
把 --base-url 换成 https://api.deepseek.com 并设置 DEEPSEEK_API_KEY，就能得到真实模型的回答。
  [turn] in 114 · out 77 · est $0.000064 · 210ms
```

### 2. 工具调用循环

```text
$ go run ./cmd/agent --base-url http://127.0.0.1:18080/v1 --api-key mock "现在几点？"
  [tool] get_current_time {"timezone":"Asia/Shanghai"}
  [ok] get_current_time {"time":"2026-11-07T21:05:09+08:00","timezone":"Asia/Shanghai","unix":1794056709,"weekday":"Saturday"} (24ms)
现在是 2026-11-07T21:05:09+08:00（Asia/Shanghai）。这是通过 get_current_time 工具得到的真实系统时间。
  [turn] in 295 · out 60 · est $0.000108 · 2 requests · 1 tool call · 252ms
```

一次用户提问发生了 **2 次模型请求**：第一次返回 `tool_calls`，本地执行工具；把结果以 `tool` 角色回填后，第二次才生成最终回答。`in 295` 是两次请求的 prompt token 之和。

### 3. 结构化输出

```text
$ go run ./cmd/agent --base-url http://127.0.0.1:18080/v1 --api-key mock `
    --schema .\schema\person.schema.json "提取：Ada 36 岁，住在上海"
  [turn] in 606 · out 41 · est $0.000187 · 100ms
{
  "age": 30,
  "city": "示例文本",
  "name": "示例文本",
  "skills": [
    "示例文本"
  ]
}
```

stdout 只输出 JSON，`[turn]` 等诊断信息走 stderr，所以可以安全地 `| jq`。结构校验失败时，会把带 JSON Path 的错误回填给模型并重试。

### 4. 断网：优雅报错

```text
$ go run ./cmd/agent --base-url http://127.0.0.1:1 --max-retries 0 "hi"
  [error] 网络连接失败
          network: dial tcp 127.0.0.1:1: connectex: No connection could be made because the target machine actively refused it.
          无法连接 127.0.0.1:1：网络不可用、代理未生效或 Base URL 错误。可先运行本地 mock 验证客户端：go run ./cmd/mockllm ...
```

退出码：成功 `0`，调用失败 `1`，参数错误 `2`，Ctrl+C `130`。

## 用法

```text
agent [flags] "问题"         单轮提问，流式输出
agent ask [flags] "问题"     同上
agent [flags]                进入交互式 REPL
agent tools                  列出内置工具（配置 KB_DSN 后含 knowledge_search）
agent kb <command>           pgvector 知识库：gen/init/ingest/search/eval/sweep/index/stats
agent version / help
```

flag 可以写在问题前，也可以写在问题后：

```powershell
agent --no-tools "你好"
agent "你好" --no-tools
agent "现在几点" --model deepseek-chat --verbose
```

前提是问题里的词不要以 `-` 开头（否则会被当成 flag）；需要时加 `--` 分隔：

```powershell
agent -- "-1 + 2 等于几"
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-model` | `deepseek-chat` | 模型名，也可用 `DEEPSEEK_MODEL` |
| `-base-url` | `https://api.deepseek.com` | 兼容 API 根地址 |
| `-api-key` | 空 | 优先读 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` |
| `-timeout` | `120s` | 单次 HTTP 请求（含流式读取） |
| `-turn-timeout` | `5m` | 单轮总超时（含工具），0 表示不限 |
| `-max-turns` | `8` | 单轮最多请求模型次数，防工具死循环 |
| `-max-retries` | `2` | 可重试错误的最大重试次数 |
| `-max-repairs` | `2` | 结构化输出校验失败后的修复次数 |
| `-max-tokens` | `0` | `max_tokens`，0 表示不发送 |
| `-temperature` | `1.0` | 传 `-1` 表示不发送该参数 |
| `-schema` | 空 | JSON Schema 文件路径，启用结构化输出 |
| `-json-mode` | `auto` | `auto\|object\|schema\|none` |
| `-tools` | 全部 | 逗号分隔，如 `calculator,get_current_time` |
| `-no-tools` | `false` | 禁用所有工具 |
| `-workdir` | `.` | `read_file` 的根目录 |
| `-show-reasoning` | `false` | 显示 `reasoning_content`（reasoner） |
| `-verbose` | `false` | 每个请求的 token / 重试 / 耗时明细 |
| `-price-in` / `-price-cached` / `-price-out` | 内置表 | 覆盖价格（USD / 1M tokens） |
| `-kb-dsn` | 空 | 启用 `knowledge_search` 的 pgvector DSN（默认取 `KB_DSN`） |
| `-kb-embed` | 按表记录 | `hash\|openai\|ollama` |
| `-kb-embed-base-url` / `-kb-embed-api-key` / `-kb-embed-model` | 按 provider | embedding API 配置 |
| `-kb-dim` / `-kb-ef-search` | `0` / `40` | 向量维度（0 表示按表记录）/ HNSW `ef_search` |

REPL 命令：

```text
/help  /reset  /tools  /cost  /model <id>  /schema <path|off>
/system <text>  /verbose  /reasoning  /price  /exit
```

## 架构

更完整的图解（模块依赖、工具调用时序、主循环流程图）见 **[docs/architecture.md](docs/architecture.md)**。

![项目结构与模块依赖](docs/architecture.png)

```text
stdin / 参数
     │
     ▼
 cmd/agent ── 参数/环境变量、REPL、渲染、Ctrl+C
     │
     ▼
 internal/agent.Agent
     │  messages: system?, user, assistant(tool_calls), tool..., assistant
     ├──────────────► internal/llm.Client.Stream
     │                     │
     │                     ├─ openai-go SSE ──► Accumulator
     │                     │      text delta ──► OnText ──► stdout
     │                     │      tool_calls ──► 按 index 拼接
     │                     │      usage chunk ──► Tokens
     │                     │
     │                     └─ 429/5xx/网络 ──► 退避重试（有上限）
     │
     ├─ tool_calls ──► tools.Registry.Execute（超时/panic 保护/截断）
     │                     └─ 结果作为 tool 消息回填
     │
     └─ schema != nil ──► ExtractJSON → Validate → 失败则 repair 消息
                                                      └─ 追加一次请求
```

## 关键实现

### 1. 流式下 tool_calls 是分片到达的，必须按 `index` 拼

OpenAI 兼容的 SSE 里，一个 tool call 不是一次性发完的：

```text
chunk 1: {"index":0,"id":"call_1","type":"function","function":{"name":"get_current_time","arguments":""}}
chunk 2: {"index":0,"function":{"arguments":"{\"time"}}
chunk 3: {"index":0,"function":{"arguments":"zone\":\"Asia/Shanghai\"}"}}
```

规律：

- `id`、`name` 通常只在第一片出现；
- 后续分片只带 `index` 和一段 `arguments` 字符串；
- 多个工具调用可以交错到达（`index=0`、`index=1` 交替），**不能按到达顺序拼**；
- 必须用 `index` 作为 key，把 arguments 按到达顺序追加。

`internal/llm/accumulator.go` 的核心：

```go
buf, ok := a.byIndex[tc.Index]
if !ok {
    buf = &toolCallBuf{index: tc.Index}
    a.byIndex[tc.Index] = buf
    a.calls = append(a.calls, buf)
}
if tc.ID != "" {
    buf.id = tc.ID
}
buf.name = mergeName(buf.name, tc.Function.Name)
buf.args.WriteString(tc.Function.Arguments)   // 纯字符串拼接，不要每片单独 json.Unmarshal
```

流结束后再 `json.Unmarshal` 完整参数。每片单独解析一定失败，因为分片可能切在字符串、转义字符甚至数字中间。

`mergeName` 还兼容了少数网关“每次重发累计 name”的行为；正常 OpenAI/DeepSeek 只发一次，不会重复。

测试：`TestAccumulatorAssemblesToolCallFragmentsByIndex`、`TestAccumulatorKeepsParallelToolCallsSeparated`。

### 2. 工具循环：消息顺序不能错

一次工具调用后的下一次请求必须长这样：

```text
assistant(tool_calls=[{id:"call_1", type:"function", function:{name, arguments}}])
tool(tool_call_id="call_1", content="工具结果")
```

要点：

- assistant 消息里的 `id`、`name`、`arguments` 必须原样回填（arguments 是拼好的完整 JSON 字符串，不是对象）；
- 每个 tool call 都必须有对应的 tool 消息，`tool_call_id` 必须匹配；
- 多个工具调用时，tool 消息按调用顺序逐条回填；
- 工具执行失败不要中断循环：把 `ERROR: ...` 作为 tool 内容回填，模型通常能自行纠正或换一种方式回答。

`internal/agent/agent.go` 的循环：

```go
for step := 0; step < maxTurns; step++ {
    res, err := client.Stream(...)
    messages = append(messages, assistantParam(res))
    if len(res.ToolCalls) > 0 {
        for _, call := range res.ToolCalls {
            out := runTool(call)                       // 超时/panic/参数校验
            messages = append(messages, ToolMessage(out, call.ID))
        }
        continue
    }
    return res
}
```

### 3. 重试：只重试“确实值得重试”的错误

| 情况 | 重试 | 说明 |
| --- | --- | --- |
| 408 / 409 / 425 / 429 | ✅ | 429 优先使用响应头 `Retry-After` |
| 5xx | ✅ | 服务端瞬时错误 |
| 连接失败 / DNS / TLS 握手 / 连接重置 | ✅ | 指数退避 |
| 请求超时（本地 deadline） | ❌ | 重发可能再次超时、浪费配额 |
| 400 / 401 / 402 / 403 / 404 / 422 | ❌ | 参数、鉴权、余额问题，重试无意义 |
| 已输出第一个可见 delta | ❌ | 重试会重复输出 |
| `context` 被取消 | ❌ | 用户主动取消 |

退避公式：`min(base * 2^(n-1), max)`，再取 50%–100% 的 jitter；`Retry-After` 优先（上限 60s）。默认 `base=500ms`、`max=8s`、最多 2 次重试。

`TestRunRetriesRateLimitBeforeOutput` 验证 429 两次后成功；`TestNoRetryAfterPartialOutput` 验证已经输出 `par` 后不再重试；`TestRequestTimeoutIsNotRetried` 验证本地超时只尝试一次。

### 4. 超时与取消分三层

| 层 | 默认 | 作用 |
| --- | --- | --- |
| 单轮 turn | 5m | 包含多次模型请求 + 所有工具执行 |
| 单次请求 | 120s | 一次 `chat/completions` 的流式读取总时长 |
| 单个工具 | 30s | 防止工具卡死拖垮整轮 |

实现方式：

- 每层都用 `context.WithTimeout` 派生，取消会向下传播；
- 不使用 `http.Client.Timeout`（它会把“正在流式读取的长回答”也砍掉），而是把 deadline 放进 request context；
- CLI 层用 `signal.NotifyContext` / 自定义 `interruptState` 捕获 Ctrl+C：单轮模式取消后退出 130，REPL 模式取消当前请求但保留会话，再按一次退出。

### 5. 结构化输出：Schema 进 prompt + response_format + 本地校验 + repair

流程：

1. 把 JSON Schema 写进 system prompt，明确“只输出一个 JSON 值，不要 Markdown”；
2. 根据 provider 选择 `response_format`：
   - OpenAI：`{"type":"json_schema","json_schema":{...}}`；
   - DeepSeek：`{"type":"json_object"}`（DeepSeek 目前不支持 `json_schema`）；
   - `reasoner` 模型：`auto` 会选择 `none`，只靠 prompt + 本地校验，避开推理模型的参数限制；
   - `auto` 会按 base URL / 模型名自动选择，也可用 `-json-mode` 强制；
3. 模型返回后先 `ExtractJSON`（容忍 ```json 围栏和前后废话），再按 Schema 校验；
4. 校验失败：把**带 JSON Path 的具体错误**追加成一条 user 消息，再请求一次（默认最多 2 次修复）；
5. 仍然失败：返回 `StructuredError`，打印所有错误并退出 1。

为什么要本地再校验一遍？即使 `json_schema` 有 strict 模式，也可能遇到：provider 不支持、模型输出被网关改写、`json_object` 只保证“是 JSON”不保证“符合 Schema”、网络截断。**服务端约束是优化，本地校验才是底线。**

Schema 支持的范围：`type`（含类型数组）、`properties`、`required`、`additionalProperties`、`items`、`enum`、`const`、`minimum/maximum`、`minLength/maxLength`、`minItems/maxItems`、`pattern`、`anyOf/oneOf/allOf`。不支持 `$ref`，遇到会明确报错而不是静默忽略。

### 6. token 与费用

流式请求必须显式要求 usage：

```go
StreamOptions: openai.ChatCompletionStreamOptionsParam{
    IncludeUsage: param.NewOpt(true),
}
```

服务端会在 `[DONE]` 前多发一个 `choices: []` 的 chunk，里面是整次请求的 usage。中断的流可能收不到这个 chunk，此时只能显示 0 并提示。

DeepSeek 的 usage 还带 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`，SDK 会放进 `ExtraFields`；代码优先读它，读不到再退回 OpenAI 的 `prompt_tokens_details.cached_tokens`。

计费公式（`internal/usage`）：

```text
uncached = prompt - cached
cost = uncached/1e6 * input_price
     + cached/1e6   * cached_input_price
     + completion/1e6 * output_price
```

默认价格表（USD / 1M tokens，可能过期，以账单为准）：DeepSeek `0.28 / 0.028 / 0.42`，GPT-4o `2.50 / 1.25 / 10.00`，GPT-4o-mini `0.15 / 0.075 / 0.60`。可用 `--price-in` 等参数覆盖。

### 7. 错误分类

`internal/llm/errors.go` 把底层错误归为 `network / timeout / auth / payment / rate_limit / server / bad_request / not_found / stream / canceled`，每类给一个中文 `Summary()` 和可执行的 `Hint()`，而不是把 SDK 的原始 JSON 直接糊到用户脸上。

例如：

- 401 → 检查 `DEEPSEEK_API_KEY` 是否与 base URL 匹配；
- 402 → 余额不足；
- 404 → 检查 base URL 是否少了 `/v1`、模型名是否存在；
- 400 → 常见是模型不支持 `response_format=json_schema`、上下文超长；
- 网络 → 检查代理，或先用本地 mock 排除客户端问题。

### 8. pgvector：归一化、索引参数与召回评测

知识库表 `kb_documents` 的 `embedding vector(N)` 维度在 `kb init` 时固定；`kb_meta` 记录
`dim / metric / normalized / embed_provider / embed_model`。写入前统一 L2 归一化，因此对单位向量：

```text
‖a-b‖² = 2 - 2·cos(a,b)
```

cosine（`<=>` / `vector_cosine_ops`）与 L2（`<->` / `vector_l2_ops`）排序等价；默认用 cosine，
因为 embedding 模长不稳定，L2 会被长短向量影响。索引 opclass 必须和 `ORDER BY` 的运算符一致。

批量写入用 `INSERT ... ON CONFLICT (id) DO UPDATE` + `pgx.Batch`，单事务分批：

```go
batch := &pgx.Batch{}
for _, d := range chunk {
    batch.Queue(upsertSQL, d.ID, d.Title, d.Content, metadataJSON, pgvector.NewVector(d.Embedding))
}
results := tx.SendBatch(ctx, batch)
```

HNSW 与 IVFFlat 的参数：

| 索引 | 建索引参数 | 查询参数 | 结论（1 万条实测） |
| --- | --- | --- | --- |
| HNSW | `m`（邻居数）、`ef_construction`（建图候选） | `ef_search`（查询候选） | `ef_search=2→32` 把 recall@5 从 0.763 拉到 0.931 |
| IVFFlat | `lists`（聚类桶数，需先有数据） | `probes`（扫几个桶） | `lists=128, probes=8` 达到 0.909；`lists` 过大会降低低 `probes` 的召回 |

评测不是“看起来相关”，而是：

1. 关闭 index scan，顺序扫描得到 exact top-10 作为 ground truth；
2. 建索引、设置 `hnsw.ef_search` / `ivfflat.probes`，取 ANN top-10；
3. `recall@5 = |ANN_5 ∩ exact_5| / 5`，`MRR@10` 是 exact top-1 的倒数排名，`Hit@5` 看源文档；
4. 扫描 `ef_search` / `probes` / `m` / `ef_construction`，输出 CSV 与 Markdown。

`recall@5` 衡量索引近似误差，`Hit@5` 衡量 embedding 质量，两者不能混为一谈。完整方法、查询计划
和 54 行原始数据见 [docs/vector-kb.md](docs/vector-kb.md) 与
[docs/benchmarks/v0.2-kb-eval.md](docs/benchmarks/v0.2-kb-eval.md)。

### 9. v0.3：切片、混合、重排与引用

切片后的表新增两列：

```sql
doc_id      text NOT NULL,
chunk_index integer NOT NULL DEFAULT 0,
UNIQUE (doc_id, chunk_index)
```

v0.2 的旧表由 `kb init` 自动迁移：补列、回填 `doc_id=id`、`chunk_index=0`。
`kb ingest --chunk 512 --overlap 64` 默认切片，`--chunk 0` 保留整篇入库。

混合检索不是把两路分数直接相加，而是 RRF：

```text
RRF(d) = Σ 1 / (60 + rank_i(d))
```

向量候选 50 + 标题 trigram 候选 50，融合后再用向量相似度为主、词法/RRF 为辅做轻量重排，
输出 top-5。词法侧必须在 `title` 上做 `word_similarity` 并走 GIN；对 30k 个长 chunk 直接算
`content` 相似度会退化为顺序扫描。

RAG 回答层：

1. 检索结果编号为 `[1]..[n]`，prompt 要求每个事实后附引用；
2. 程序用正则抽取 `[n]`，检查是否在 `1..n` 内；
3. 越界时把具体错误回填给生成器重试，仍失败则走 extractive 兜底；
4. top score 低于阈值直接拒答；
5. 评测输出引用有效率、引用覆盖率、Gold 文档命中率、负样本拒答率。

v0.3 实测：`recall@5=0.9313`、`Hit@5=0.9967`、检索 p95 49.72 ms、补分 p95 3.81 ms、重排 p95 0.67 ms；
生成侧引用有效率 100%、覆盖率 100%、Gold 命中 100%、负样本拒答 10/10（手写集 5/5）。
完整设计见 [docs/v0.3-rag.md](docs/v0.3-rag.md)。

## 测试

```powershell
go test ./... -count=1
go vet ./...
```

涉及网络的测试全部使用 `httptest` 启动假 SSE 服务，不需要 Key、不访问外网。重点用例：

| 用例 | 覆盖点 |
| --- | --- |
| `TestAccumulatorAssemblesToolCallFragmentsByIndex` | 分片 arguments 拼接 |
| `TestAccumulatorKeepsParallelToolCallsSeparated` | 多工具 index 交错 |
| `TestAccumulatorTextReasoningAndDeepSeekUsage` | 文本/reasoning/DeepSeek 缓存 token |
| `TestRunExecutesToolAndFeedsResultBack` | 完整工具循环 + 第二次请求的消息结构 |
| `TestParallelToolCallsAreExecutedInIndexOrder` | 多个工具调用按 index 执行/回填 |
| `TestRunRetriesRateLimitBeforeOutput` | 429 + `Retry-After` + 重试回调 |
| `TestNoRetryAfterPartialOutput` | 已输出后禁止重试 |
| `TestRequestTimeoutIsNotRetried` | 本地超时不重试 |
| `TestContextCancellationDuringStream` | 流中取消 |
| `TestStructuredOutputRepair` | Schema 校验失败 → repair → 成功 |
| `TestStructuredOutputGivesUpAfterRepairs` | 修复次数耗尽 |
| `TestToolErrorIsReportedToModel` | 工具错误回填给模型 |
| `TestOfflineErrorHasActionableHint` | 断网错误分类与提示 |
| `TestReadFileStaysInsideRoot` | 读文件不能逃逸 workdir |
| `TestRunStructuredOutput`（CLI） | stdout 只输出 JSON |
| `TestCosineAndL2AgreeOnUnitVectors` | 归一化后 cosine/L2 排序等价 |
| `TestHashEmbedderRelatedTextsRankHigher` | 离线 embedding 的相似度方向 |
| `TestOpenAIEmbedderBatchesOrdersAndAuthenticates` | embedding 批处理、乱序 index、鉴权 |
| `TestStoreIntegration` | 真实 pgvector：upsert / HNSW / IVFFlat / filter |
| `TestSearchToolBuildsFilterAndReturnsResults` | `knowledge_search` 参数与过滤 |
| `TestChunkDocumentSplitsAndOverlaps` | 切片 ID、chunk_index、重叠与边界 |
| `TestGenerateGold` | 30 可答 + 10 不可答金标与确定性 |
| `TestAnswerValidatesCitationsAndCoverage` | `[n]` 校验与覆盖率 |
| `TestAnswerRetriesInvalidCitationThenFallsBack` | 越界引用回填重试与兜底 |

## 面试可以怎么讲

1. **流式 tool_calls 为什么必须按 index 拼？**
   因为 id/name 只在首片，arguments 被切成多段，且多个调用会交错；index 是同一 choice 内稳定的调用序号。先按 index 收集，流结束后再整体 `json.Unmarshal`。

2. **怎么知道流结束了？usage 在哪？**
   SSE 的 `data: [DONE]` 由 SDK 处理；`include_usage=true` 时最后一个业务 chunk 的 `choices` 为空、`usage` 有值。中断时可能没有 usage。

3. **为什么不能无脑重试？**
   已输出会重复；工具已执行可能产生副作用；请求超时重发可能再次超时。原则：只在“还没有可见输出”且错误可恢复时重试。

4. **429 怎么处理？**
   优先 `Retry-After`（秒数或 HTTP 日期），否则指数退避 + jitter；设置最大重试次数和最大延迟，避免雪崩。

5. **为什么不用 `http.Client.Timeout`？**
   它覆盖整个响应体读取，会误杀正常的长流。用 request context deadline，配合 turn/tool 层 deadline 分层控制。

6. **`json_schema`、`json_object`、function calling 的区别？**
   `json_schema` 是服务端约束输出结构（OpenAI structured outputs）；`json_object` 只保证是合法 JSON；function calling 是让模型选择函数并给参数。三者可以组合，但本地都要校验。

7. **结构化输出失败怎么重试？**
   不要只说“格式不对”，要把 `$.age: expected integer, got string` 这种具体错误回填，并保留上一次输出作为 assistant 历史，让模型知道错在哪；限制修复次数，避免死循环。

8. **工具消息协议最容易踩什么坑？**
   assistant 的 `tool_calls` 必须原样回填；每个 call 都要有 `tool_call_id` 匹配的 tool 消息；arguments 必须是完整 JSON 字符串；漏一条就 400。

9. **token 费用怎么算？**
   cached 是 prompt 的子集，不能重复计费；DeepSeek 有缓存命中价；reasoning token 计入 completion；流式 usage 在最后一块。

10. **并发工具调用怎么做？**
    当前串行执行（简单、顺序稳定、便于限流）。要并行可以用 `errgroup`，但要注意：结果仍要按 tool_call 顺序回填、共享限流、单个工具超时不能取消整轮。

11. **上下文超长怎么办？**
    目前保留完整历史，靠 `max-turns` 限制单轮。生产上需要 token 预算 + 滑动窗口/摘要/工具结果截断；本项目的工具结果已按 8000 字符截断。

12. **怎么接新 provider？**
    只要兼容 `POST /chat/completions` + SSE + tool_calls，改 `--base-url`/`--model` 即可；差异（`response_format`、usage 字段、reasoning 字段）集中在 `internal/llm` 和 `internal/usage`。

## 已知限制

- JSON Schema 不支持 `$ref`/`$defs`，复杂 Schema 需要先展开；
- 工具串行执行，没有并行调用；
- 对话历史不做 token 预算/裁剪，长会话可能超上下文；
- 价格表是静态估算，不包含汇率、批处理折扣、缓存写入费等；
- 只支持文本 + function tools，不含图片/音频/Responses API；
- `deepseek-reasoner` 不支持 function calling，使用它时请加 `-no-tools`（结构化输出会自动退化为 prompt-only 校验）；
- `mockllm` 只是协议演示，不具备真实模型能力；
- 向量基准使用合成语料与离线 `hash` embedding；本地 `bge-small-zh-v1.5` 已实测（512 维），
  bge-m3 ONNX 模型/服务已就绪但 CPU 全量约 10 小时，3-small 因无额度仍为空；
- 知识库已有 RRF 混合检索（pg_trgm + 向量）、轻量 rerank 和邻居扩展；仍没有 cross-encoder
  语义重排和租户 ACL。生产上应在 SQL 层强制 `tenant_id` 过滤，不能只靠 prompt。

## 版本与发布

当前基线是 `v0.4.1`。版本号只有一个来源：

```text
internal/version/version.go
```

发布构建注入版本和 commit：

```powershell
go build -ldflags `
  "-X agentcli/internal/version.Version=0.4.1 -X agentcli/internal/version.Commit=$(git rev-parse --short HEAD)" `
  -o bin/agent.exe ./cmd/agent
```

```text
$ .\bin\agent.exe version
agent 0.4.1 (abc1234)
```

- 分支模型、版本规则、release/hotfix 流程：[docs/releasing.md](docs/releasing.md)
- 版本变更记录：[CHANGELOG.md](CHANGELOG.md)
- CI：Go 1.25、gofmt、`go vet`、`go test`、`go build`，见 [.github/workflows/ci.yml](.github/workflows/ci.yml)

## 依赖

- Go 1.25+
- `github.com/openai/openai-go v1.12.0`
- `github.com/jackc/pgx/v5 v5.12.0`
- `github.com/pgvector/pgvector-go v0.4.1`
- 其余仅标准库（`time/tzdata` 用于 Windows 上的 IANA 时区）
