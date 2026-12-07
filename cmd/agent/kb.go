package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"agentcli/internal/kb"
)

// runKB dispatches `agent kb ...`. It is deliberately a separate flag universe
// from the chat command so KB maintenance does not pull in LLM settings.
func runKB(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printKBUsage(stderr)
		return 2
	}
	switch args[0] {
	case "help", "-h", "--help":
		printKBUsage(stdout)
		return 0
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	switch args[0] {
	case "gen":
		return kbGen(ctx, args[1:], stdout, stderr)
	case "init":
		return kbInit(ctx, args[1:], stdout, stderr)
	case "ingest":
		return kbIngest(ctx, args[1:], stdout, stderr)
	case "index":
		return kbIndex(ctx, args[1:], stdout, stderr)
	case "stats":
		return kbStats(ctx, args[1:], stdout, stderr)
	case "search":
		return kbSearch(ctx, args[1:], stdout, stderr)
	case "ask":
		return kbAsk(ctx, args[1:], stdout, stderr)
	case "eval":
		return kbEval(ctx, args[1:], stdout, stderr)
	case "sweep":
		return kbSweep(ctx, args[1:], stdout, stderr)
	default:
		fmt.Fprintf(stderr, "未知 kb 子命令 %q\n\n", args[0])
		printKBUsage(stderr)
		return 2
	}
}

func printKBUsage(w io.Writer) {
	fmt.Fprint(w, `agent kb — pgvector 知识库与召回评测

用法：
  agent kb gen     --n 10000 --queries 300 --out datasets/kb-10k
  agent kb init    --dsn "$KB_DSN" --dim 384 --metric cosine
  agent kb ingest  --dsn "$KB_DSN" --file datasets/kb-10k/corpus.jsonl --embed hash
  agent kb search  --dsn "$KB_DSN" "支付回调乱序怎么处理" --top-k 5
  agent kb ask     --dsn "$KB_DSN" "支付回调乱序怎么处理"
  agent kb eval    --dsn "$KB_DSN" --queries datasets/kb-10k/queries.jsonl
  agent kb sweep   --dsn "$KB_DSN" --queries datasets/kb-10k/queries.jsonl --out sweep.csv
  agent kb index   --dsn "$KB_DSN" --type hnsw --m 16 --ef-construction 64
  agent kb stats   --dsn "$KB_DSN"

子命令：
  gen      生成确定性合成语料与带标签查询（无需数据库）
  init     建 vector 扩展、表、metadata GIN 索引；--recreate 会清空数据
  ingest   批量 embedding + upsert，可选建 HNSW/IVFFlat 索引
  search   向量检索，支持 metadata 过滤与 JSON 输出
  ask      带引用的 RAG 回答（[n] + doc_id 来源 + 拒答）
  eval     对一组查询输出 recall@k、MRR@10、Hit@k 与延迟
  sweep    扫描 HNSW ef_search / IVFFlat probes 和建索引参数，输出 CSV/Markdown
  index    重建或删除向量索引
  stats    文档数、embedding 模型、索引定义与磁盘占用

Embedding：
  --embed hash                 离线确定性基线（默认，无 Key，384 维）
  --embed openai               任意 OpenAI 兼容 /embeddings（默认 text-embedding-3-small）
  --embed ollama               本地 bge-m3（默认 http://127.0.0.1:11434/v1，1024 维）

环境变量：
  KB_DSN / AGENT_KB_DSN        默认数据库连接串
  KB_EMBED_API_KEY / OPENAI_API_KEY
`)
}

// embedFlags are shared by ingest and query commands.
type embedFlags struct {
	provider string
	baseURL  string
	apiKey   string
	model    string
	dim      int
	batch    int
}

func addEmbedFlags(fs *flag.FlagSet, f *embedFlags) {
	fs.StringVar(&f.provider, "embed", "", "embedding provider：hash|openai|ollama（默认按表记录自动选择）")
	fs.StringVar(&f.baseURL, "embed-base-url", envOr("KB_EMBED_BASE_URL"), "OpenAI 兼容 /embeddings 根地址")
	fs.StringVar(&f.apiKey, "embed-api-key", envOr("KB_EMBED_API_KEY", "OPENAI_API_KEY"), "embedding API Key")
	fs.StringVar(&f.model, "embed-model", envOr("KB_EMBED_MODEL"), "embedding 模型名")
	fs.IntVar(&f.dim, "dim", 0, "向量维度（0 表示按 provider/模型默认值）")
	fs.IntVar(&f.batch, "embed-batch", intFromEnv("KB_EMBED_BATCH", 64), "每个 embedding 请求的文本数")
}

func (f embedFlags) config() kb.EmbedConfig {
	return kb.EmbedConfig{
		Provider:  f.provider,
		BaseURL:   f.baseURL,
		APIKey:    f.apiKey,
		Model:     f.model,
		Dim:       f.dim,
		BatchSize: f.batch,
	}
}

// embedderForStore resolves the embedding config from the table metadata when
// the flags are omitted, then rejects a model/dimension mismatch. Mixing
// models in one table is the single easiest way to destroy recall silently.
func embedderForStore(ctx context.Context, store *kb.Store, f embedFlags) (kb.Embedder, kb.Meta, error) {
	meta, err := store.Meta(ctx)
	if err != nil {
		return nil, meta, err
	}
	cfg := f.config()
	if cfg.Provider == "" {
		cfg.Provider = meta.Provider
	}
	if cfg.Provider == "" {
		cfg.Provider = "hash"
	}
	if cfg.Model == "" && meta.Model != "" {
		cfg.Model = meta.Model
	}
	if cfg.Dim == 0 {
		cfg.Dim = meta.Dim
	}
	emb, err := kb.NewEmbedder(cfg)
	if err != nil {
		return nil, meta, err
	}
	if emb.Dimension() != meta.Dim {
		return nil, meta, fmt.Errorf("表里是 vector(%d)，但 %s/%s 输出 %d 维；请用 --dim %d 并重建，或换匹配的模型",
			meta.Dim, emb.Provider(), emb.Model(), emb.Dimension(), meta.Dim)
	}
	if meta.Provider != "" && (emb.Provider() != meta.Provider || emb.Model() != meta.Model) {
		return nil, meta, fmt.Errorf("表是用 %s/%s 建的，当前是 %s/%s；禁止混用 embedding 模型，需先 `agent kb init --recreate`",
			meta.Provider, meta.Model, emb.Provider(), emb.Model())
	}
	return emb, meta, nil
}

func openKB(ctx context.Context, dsn string) (*kb.Store, error) {
	if dsn == "" {
		return nil, fmt.Errorf("缺少 --dsn（也可设置 KB_DSN），例如 postgres://postgres:agentkb@127.0.0.1:55432/agentkb?sslmode=disable")
	}
	return kb.Open(ctx, dsn)
}

func newKBFlagSet(name string, stderr io.Writer) *flag.FlagSet {
	fs := flag.NewFlagSet("agent kb "+name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	return fs
}

func parseKBFlags(fs *flag.FlagSet, args []string, stderr io.Writer) int {
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	return -1
}

func defaultDSN() string { return envOr("KB_DSN", "AGENT_KB_DSN") }

// ---------------------------------------------------------------- gen

func kbGen(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("gen", stderr)
	n := fs.Int("n", 10000, "生成文档数")
	queries := fs.Int("queries", 300, "生成查询数")
	seed := fs.Int64("seed", 42, "随机种子（结果可复现）")
	profile := fs.String("profile", "short", "语料形态：short（v0.2 兼容）| long（v0.3 切片评测）")
	gold := fs.Int("gold", 40, "生成标金查询数量（30 可答 + 10 不可答；0 关闭）")
	out := fs.String("out", filepath.Join("datasets", "kb-10k"), "输出目录")
	if code := parseKBFlags(fs, args, stderr); code >= 0 {
		return code
	}
	if *profile != "short" && *profile != "long" {
		fmt.Fprintln(stderr, "参数错误：--profile 必须是 short 或 long")
		return 2
	}
	start := time.Now()
	docs, qs, err := kb.GenerateCorpusProfile(*seed, *n, *queries, *profile == "long")
	if err != nil {
		fmt.Fprintf(stderr, "生成失败：%v\n", err)
		return 1
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		fmt.Fprintf(stderr, "创建目录失败：%v\n", err)
		return 1
	}
	corpusPath := filepath.Join(*out, "corpus.jsonl")
	queriesPath := filepath.Join(*out, "queries.jsonl")
	if err := writeJSONL(corpusPath, docs); err != nil {
		fmt.Fprintf(stderr, "写入 %s 失败：%v\n", corpusPath, err)
		return 1
	}
	if err := writeJSONL(queriesPath, qs); err != nil {
		fmt.Fprintf(stderr, "写入 %s 失败：%v\n", queriesPath, err)
		return 1
	}
	if *gold > 0 {
		goldPath := filepath.Join(*out, "gold.jsonl")
		if err := writeJSONL(goldPath, kb.GenerateGold(docs, *seed, *gold)); err != nil {
			fmt.Fprintf(stderr, "写入 %s 失败：%v\n", goldPath, err)
			return 1
		}
		fmt.Fprintf(stdout, "      %s\n", goldPath)
	}
	fmt.Fprintf(stdout, "[gen] %d docs · %d queries · seed=%d · profile=%s · %s\n", len(docs), len(qs), *seed, *profile, time.Since(start).Round(time.Millisecond))
	fmt.Fprintf(stdout, "      %s\n      %s\n", corpusPath, queriesPath)
	return 0
}

func writeJSONL[T any](path string, rows []T) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := bufio.NewWriterSize(f, 1<<20)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	for _, row := range rows {
		if err := enc.Encode(row); err != nil {
			return err
		}
	}
	return w.Flush()
}

func readJSONL[T any](path string) ([]T, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1<<20), 64<<20)
	var out []T
	line := 0
	for scanner.Scan() {
		line++
		text := strings.TrimSpace(scanner.Text())
		if text == "" {
			continue
		}
		var row T
		if err := json.Unmarshal([]byte(text), &row); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, line, err)
		}
		out = append(out, row)
	}
	return out, scanner.Err()
}

// ---------------------------------------------------------------- init

func kbInit(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("init", stderr)
	dsn := fs.String("dsn", defaultDSN(), "PostgreSQL DSN")
	dim := fs.Int("dim", 384, "向量维度（必须与 embedding 模型一致）")
	metric := fs.String("metric", "cosine", "距离度量：cosine|l2")
	recreate := fs.Bool("recreate", false, "删除并重建表（会清空已有数据）")
	if code := parseKBFlags(fs, args, stderr); code >= 0 {
		return code
	}
	m, err := kb.ParseMetric(*metric)
	if err != nil {
		fmt.Fprintf(stderr, "参数错误：%v\n", err)
		return 2
	}
	store, err := openKB(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	defer store.Close()
	if *recreate {
		fmt.Fprintln(stderr, "[warn] --recreate 会删除 kb_documents 与 kb_meta")
	}
	if err := store.Init(ctx, kb.InitOptions{Dim: *dim, Metric: m, Recreate: *recreate}); err != nil {
		fmt.Fprintf(stderr, "初始化失败：%v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "[init] table=kb_documents · vector(%d) · metric=%s · normalized=true\n", *dim, m)
	return 0
}

// ---------------------------------------------------------------- ingest

func kbIngest(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("ingest", stderr)
	dsn := fs.String("dsn", defaultDSN(), "PostgreSQL DSN")
	file := fs.String("file", filepath.Join("datasets", "kb-10k", "corpus.jsonl"), "JSONL 语料路径")
	batch := fs.Int("batch", 256, "每批 upsert 行数")
	chunkSize := fs.Int("chunk", 512, "切片大小（字符/rune，0 表示整篇入库，保留 v0.2 行为）")
	overlap := fs.Int("overlap", 64, "切片重叠字符数")
	replace := fs.Bool("replace", true, "先按 doc_id 删除旧切片再写入（默认开启；--replace=false 保留追加语义）")
	buildIndex := fs.String("build-index", "hnsw", "入库后建索引：hnsw|ivfflat|none")
	m := fs.Int("m", 16, "HNSW m")
	efc := fs.Int("ef-construction", 64, "HNSW ef_construction")
	lists := fs.Int("lists", 128, "IVFFlat lists")
	var embFlags embedFlags
	addEmbedFlags(fs, &embFlags)
	if code := parseKBFlags(fs, args, stderr); code >= 0 {
		return code
	}
	if *chunkSize < 0 || *overlap < 0 || (*chunkSize > 0 && *overlap >= *chunkSize) {
		fmt.Fprintln(stderr, "参数错误：--chunk 必须 >=0，--overlap 必须 >=0 且小于 --chunk")
		return 2
	}
	docs, err := readJSONL[kb.Document](*file)
	if err != nil {
		fmt.Fprintf(stderr, "读取语料失败：%v\n", err)
		return 1
	}
	if len(docs) == 0 {
		fmt.Fprintln(stderr, "语料为空")
		return 1
	}
	docIDs := make([]string, 0, len(docs))
	for _, d := range docs {
		docIDs = append(docIDs, d.ID)
	}
	chunks, err := kb.ChunkDocuments(docs, *chunkSize, *overlap)
	if err != nil {
		fmt.Fprintf(stderr, "切片失败：%v\n", err)
		return 1
	}
	docs = chunks
	store, err := openKB(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	defer store.Close()
	emb, meta, err := embedderForStore(ctx, store, embFlags)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	if err := store.EnsureEmbedding(ctx, emb.Provider(), emb.Model(), emb.Dimension()); err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	if *replace {
		deleted, err := store.DeleteDocs(ctx, docIDs)
		if err != nil {
			fmt.Fprintf(stderr, "清理旧切片失败：%v\n", err)
			return 1
		}
		fmt.Fprintf(stderr, "  [replace] deleted %d old chunks\n", deleted)
	}
	fmt.Fprintf(stdout, "[ingest] %d docs → %d chunks (chunk=%d overlap=%d) · embed=%s/%s · %d dims · metric=%s\n",
		len(docIDs), len(docs), *chunkSize, *overlap, emb.Provider(), emb.Model(), emb.Dimension(), meta.Metric)

	start := time.Now()
	// Embed in chunks to bound memory and show progress on slow API models.
	chunk := embFlags.batch
	if chunk <= 0 {
		chunk = 64
	}
	for startIdx := 0; startIdx < len(docs); startIdx += chunk {
		end := startIdx + chunk
		if end > len(docs) {
			end = len(docs)
		}
		texts := make([]string, 0, end-startIdx)
		for _, d := range docs[startIdx:end] {
			texts = append(texts, d.Title+"\n"+d.Content)
		}
		vectors, err := emb.Embed(ctx, texts)
		if err != nil {
			fmt.Fprintf(stderr, "embedding 失败（文档 %d-%d）：%v\n", startIdx, end-1, err)
			return 1
		}
		if len(vectors) != len(texts) {
			fmt.Fprintf(stderr, "embedding 数量不匹配：%d vs %d\n", len(vectors), len(texts))
			return 1
		}
		for i := range vectors {
			docs[startIdx+i].Embedding = vectors[i]
		}
		if end == len(docs) || end%1000 == 0 {
			fmt.Fprintf(stderr, "  [embed] %d/%d (%.0f%%)\n", end, len(docs), float64(end)*100/float64(len(docs)))
		}
	}

	written, err := store.Upsert(ctx, docs, *batch)
	if err != nil {
		fmt.Fprintf(stderr, "upsert 失败：%v\n", err)
		return 1
	}
	upsertTime := time.Since(start)
	total, _ := store.Count(ctx)
	fmt.Fprintf(stdout, "[ingest] upserted %d · table rows=%d · %s · %.0f docs/s\n",
		written, total, upsertTime.Round(time.Millisecond), float64(written)/upsertTime.Seconds())

	if *buildIndex != "" && !strings.EqualFold(*buildIndex, "none") {
		spec := kb.IndexSpec{Type: kb.IndexType(strings.ToLower(*buildIndex)), M: *m, EfConstruction: *efc, Lists: *lists}
		if err := spec.Validate(); err != nil {
			fmt.Fprintf(stderr, "索引参数错误：%v\n", err)
			return 2
		}
		buildStart := time.Now()
		if err := store.BuildIndex(ctx, spec); err != nil {
			fmt.Fprintf(stderr, "建索引失败：%v\n", err)
			return 1
		}
		_, size, _ := store.IndexInfo(ctx)
		fmt.Fprintf(stdout, "[index] %s · %s · %s\n", spec, time.Since(buildStart).Round(time.Millisecond), humanBytes(size))
	}
	return 0
}

// ---------------------------------------------------------------- index

func kbIndex(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("index", stderr)
	dsn := fs.String("dsn", defaultDSN(), "PostgreSQL DSN")
	typ := fs.String("type", "hnsw", "索引类型：hnsw|ivfflat|none")
	m := fs.Int("m", 16, "HNSW m")
	efc := fs.Int("ef-construction", 64, "HNSW ef_construction")
	lists := fs.Int("lists", 128, "IVFFlat lists")
	if code := parseKBFlags(fs, args, stderr); code >= 0 {
		return code
	}
	store, err := openKB(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	defer store.Close()
	spec := kb.IndexSpec{Type: kb.IndexType(strings.ToLower(*typ)), M: *m, EfConstruction: *efc, Lists: *lists}
	if err := spec.Validate(); err != nil {
		fmt.Fprintf(stderr, "索引参数错误：%v\n", err)
		return 2
	}
	start := time.Now()
	if err := store.BuildIndex(ctx, spec); err != nil {
		fmt.Fprintf(stderr, "建索引失败：%v\n", err)
		return 1
	}
	def, size, _ := store.IndexInfo(ctx)
	if def == "" {
		fmt.Fprintf(stdout, "[index] dropped (no vector index)\n")
		return 0
	}
	fmt.Fprintf(stdout, "[index] %s · %s · %s\n%s\n", spec, time.Since(start).Round(time.Millisecond), humanBytes(size), def)
	return 0
}

// ---------------------------------------------------------------- stats

func kbStats(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := newKBFlagSet("stats", stderr)
	dsn := fs.String("dsn", defaultDSN(), "PostgreSQL DSN")
	if code := parseKBFlags(fs, args, stderr); code >= 0 {
		return code
	}
	store, err := openKB(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(stderr, "%v\n", err)
		return 1
	}
	defer store.Close()
	st, err := store.Stats(ctx)
	if err != nil {
		fmt.Fprintf(stderr, "读取统计失败：%v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "documents : %d\n", st.Documents)
	fmt.Fprintf(stdout, "chunks    : %d\n", st.Chunks)
	fmt.Fprintf(stdout, "embedding : %s/%s · %d dims · metric=%s · normalized=%v\n",
		orDash(st.Meta.Provider), orDash(st.Meta.Model), st.Meta.Dim, st.Meta.Metric, st.Meta.Normalized)
	fmt.Fprintf(stdout, "table     : %s\n", humanBytes(st.TableBytes))
	if st.IndexDef == "" {
		fmt.Fprintln(stdout, "index     : (none; run `agent kb index`)")
	} else {
		fmt.Fprintf(stdout, "index     : %s · %s\n", humanBytes(st.IndexBytes), st.IndexDef)
	}
	return 0
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func humanBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(n)/float64(div), "KMGTPE"[exp])
}

func intFromEnv(key string, def int) int {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return def
	}
	var n int
	if _, err := fmt.Sscanf(v, "%d", &n); err != nil || n <= 0 {
		return def
	}
	return n
}
