// Command agentsrv exposes the agent loop as an HTTP/SSE service.
//
// It is intentionally small: one process, one shared llm.Client, one
// concurrency semaphore, and optional pgxpool. /debug/pprof is mounted for
// profiling; /metrics exposes four counters.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/pprof"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"agentcli/internal/agent"
	"agentcli/internal/llm"
	"agentcli/internal/tools"
	"agentcli/internal/version"
)

type config struct {
	addr           string
	baseURL        string
	apiKey         string
	model          string
	system         string
	maxTurns       int
	maxConcurrency int
	turnTimeout    time.Duration
	fake           bool

	dbDSN      string
	dbMaxConns int
	dbMinConns int
	dbCheck    bool
}

type counters struct {
	requests  atomic.Int64
	active    atomic.Int64
	rejected  atomic.Int64
	failed    atomic.Int64
	completed atomic.Int64
	accepted  atomic.Int64
	toolCalls atomic.Int64
}

type server struct {
	cfg      config
	client   *llm.Client
	registry *tools.Registry
	pool     *pgxpool.Pool
	metrics  counters
	sem      chan struct{}
}

func main() {
	cfg := parseFlags()
	if err := run(cfg); err != nil {
		log.Fatal(err)
	}
}

func parseFlags() config {
	var cfg config
	flag.StringVar(&cfg.addr, "addr", "127.0.0.1:8080", "listen address")
	flag.StringVar(&cfg.baseURL, "base-url", "http://127.0.0.1:18080/v1", "OpenAI-compatible base URL")
	flag.StringVar(&cfg.apiKey, "api-key", "mock", "provider API key")
	flag.StringVar(&cfg.model, "model", "mock", "model name")
	flag.StringVar(&cfg.system, "system", "", "system prompt (empty uses agent default)")
	flag.IntVar(&cfg.maxTurns, "max-turns", 4, "max model requests per turn")
	flag.IntVar(&cfg.maxConcurrency, "max-concurrency", 8, "max concurrent /v1/chat requests (0 = unlimited)")
	flag.DurationVar(&cfg.turnTimeout, "turn-timeout", 2*time.Minute, "per-turn timeout around agent.Run")
	flag.BoolVar(&cfg.fake, "fake", false, "return three fake SSE deltas instead of calling a model")
	flag.StringVar(&cfg.dbDSN, "db-dsn", "", "optional PostgreSQL DSN to exercise pgxpool")
	flag.IntVar(&cfg.dbMaxConns, "db-max-conns", 10, "pgxpool MaxConns when -db-dsn is set")
	flag.IntVar(&cfg.dbMinConns, "db-min-conns", 2, "pgxpool MinConns when -db-dsn is set")
	flag.BoolVar(&cfg.dbCheck, "db-check", true, "run SELECT 1 per chat request when -db-dsn is set")
	flag.Parse()
	return cfg
}

var httpToolWhitelist = map[string]bool{
	"get_current_time": true,
	"calculator":       true,
}

// buildRegistry is the HTTP-side tool boundary. read_file is intentionally
// absent: a remote request must never be able to read local files.
func buildRegistry() (*tools.Registry, error) {
	registry := tools.NewRegistry(8000)
	for _, t := range tools.Builtins(".") {
		if !httpToolWhitelist[t.Name] {
			continue
		}
		if err := registry.Add(t); err != nil {
			return nil, fmt.Errorf("register tool %s: %w", t.Name, err)
		}
	}
	return registry, nil
}

func run(cfg config) error {
	if cfg.turnTimeout <= 0 {
		cfg.turnTimeout = 2 * time.Minute
	}
	client := llm.New(llm.Config{
		BaseURL:        cfg.baseURL,
		APIKey:         cfg.apiKey,
		Model:          cfg.model,
		RequestTimeout: cfg.turnTimeout + 30*time.Second,
		MaxRetries:     0,
	})
	registry, err := buildRegistry()
	if err != nil {
		return err
	}

	srv := &server{
		cfg:      cfg,
		client:   client,
		registry: registry,
		sem:      make(chan struct{}, max(1, cfg.maxConcurrency)),
	}
	if cfg.maxConcurrency <= 0 {
		srv.sem = nil // unlimited; active is still tracked
	}

	if cfg.dbDSN != "" {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		pc, err := pgxpool.ParseConfig(cfg.dbDSN)
		if err != nil {
			return fmt.Errorf("parse db dsn: %w", err)
		}
		pc.MaxConns = int32(max(1, cfg.dbMaxConns))
		pc.MinConns = int32(max(0, cfg.dbMinConns))
		pc.MaxConnIdleTime = 5 * time.Minute
		pc.HealthCheckPeriod = 30 * time.Second
		pool, err := pgxpool.NewWithConfig(ctx, pc)
		if err != nil {
			return fmt.Errorf("create pgxpool: %w", err)
		}
		if err := pool.Ping(ctx); err != nil {
			pool.Close()
			return fmt.Errorf("ping pgxpool: %w", err)
		}
		srv.pool = pool
		defer pool.Close()
		log.Printf("pgxpool ready: max=%d min=%d", pc.MaxConns, pc.MinConns)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", srv.handleHealth)
	mux.HandleFunc("/metrics", srv.handleMetrics)
	mux.HandleFunc("/v1/chat", srv.handleChat)
	mux.HandleFunc("/debug/pprof/", pprof.Index)
	mux.HandleFunc("/debug/pprof/cmdline", pprof.Cmdline)
	mux.HandleFunc("/debug/pprof/profile", pprof.Profile)
	mux.HandleFunc("/debug/pprof/symbol", pprof.Symbol)
	mux.HandleFunc("/debug/pprof/trace", pprof.Trace)

	httpSrv := &http.Server{
		Addr:              cfg.addr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		log.Printf("agentsrv %s listening on %s (fake=%v, max_concurrency=%d)", version.String(), cfg.addr, cfg.fake, cfg.maxConcurrency)
		errCh <- httpSrv.ListenAndServe()
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	select {
	case err := <-errCh:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	case <-stop:
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		return httpSrv.Shutdown(ctx)
	}
}

func (s *server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "GET only", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"status":  "ok",
		"version": version.String(),
		"fake":    s.cfg.fake,
	})
}

func (s *server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	fmt.Fprintf(w, "# HELP agentsrv_requests_total Accepted /v1/chat requests.\n")
	fmt.Fprintf(w, "# TYPE agentsrv_requests_total counter\nagentsrv_requests_total %d\n", s.metrics.requests.Load())
	fmt.Fprintf(w, "# HELP agentsrv_requests_active In-flight /v1/chat requests.\n")
	fmt.Fprintf(w, "# TYPE agentsrv_requests_active gauge\nagentsrv_requests_active %d\n", s.metrics.active.Load())
	fmt.Fprintf(w, "# HELP agentsrv_requests_rejected_total Requests rejected by the concurrency limit.\n")
	fmt.Fprintf(w, "# TYPE agentsrv_requests_rejected_total counter\nagentsrv_requests_rejected_total %d\n", s.metrics.rejected.Load())
	fmt.Fprintf(w, "# HELP agentsrv_requests_failed_total Requests that failed after being accepted.\n")
	fmt.Fprintf(w, "# TYPE agentsrv_requests_failed_total counter\nagentsrv_requests_failed_total %d\n", s.metrics.failed.Load())
	fmt.Fprintf(w, "# HELP agentsrv_requests_accepted_total Requests accepted for model execution.\n")
	fmt.Fprintf(w, "# TYPE agentsrv_requests_accepted_total counter\nagentsrv_requests_accepted_total %d\n", s.metrics.accepted.Load())
	fmt.Fprintf(w, "# HELP agentsrv_tool_calls_total Tool calls started by the agent.\n")
	fmt.Fprintf(w, "# TYPE agentsrv_tool_calls_total counter\nagentsrv_tool_calls_total %d\n", s.metrics.toolCalls.Load())
	fmt.Fprintf(w, "# HELP agentsrv_requests_completed_total Requests that completed with SSE [DONE].\n")
	fmt.Fprintf(w, "# TYPE agentsrv_requests_completed_total counter\nagentsrv_requests_completed_total %d\n", s.metrics.completed.Load())
	if s.pool != nil {
		st := s.pool.Stat()
		fmt.Fprintf(w, "# TYPE agentsrv_db_pool_total_conns gauge\nagentsrv_db_pool_total_conns %d\n", st.TotalConns())
		fmt.Fprintf(w, "# TYPE agentsrv_db_pool_idle_conns gauge\nagentsrv_db_pool_idle_conns %d\n", st.IdleConns())
	}
}

type chatRequest struct {
	Message string `json:"message"`
	Prompt  string `json:"prompt"`
}

func (s *server) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	s.metrics.requests.Add(1)
	if s.sem != nil {
		select {
		case s.sem <- struct{}{}:
		default:
			s.metrics.rejected.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("Retry-After", "1")
			w.WriteHeader(http.StatusTooManyRequests)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": "too many concurrent requests"})
			return
		}
		defer func() { <-s.sem }()
	}
	s.metrics.active.Add(1)
	defer s.metrics.active.Add(-1)

	var req chatRequest
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	if err := dec.Decode(&req); err != nil {
		s.metrics.failed.Add(1)
		http.Error(w, "bad json: "+err.Error(), http.StatusBadRequest)
		return
	}
	message := strings.TrimSpace(req.Message)
	if message == "" {
		message = strings.TrimSpace(req.Prompt)
	}
	if message == "" {
		s.metrics.failed.Add(1)
		http.Error(w, "message is required", http.StatusBadRequest)
		return
	}
	if s.pool != nil && s.cfg.dbCheck {
		var one int
		if err := s.pool.QueryRow(r.Context(), "SELECT 1").Scan(&one); err != nil {
			s.metrics.failed.Add(1)
			http.Error(w, "db check failed: "+err.Error(), http.StatusServiceUnavailable)
			return
		}
	}

	fl, ok := w.(http.Flusher)
	if !ok {
		s.metrics.failed.Add(1)
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	s.metrics.accepted.Add(1)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	writeSSE(w, fl, map[string]any{"delta": ""}) // establish the stream
	if s.cfg.fake {
		for _, part := range []string{"这是", "一段", "假流。"} {
			writeSSE(w, fl, map[string]any{"delta": part})
			time.Sleep(10 * time.Millisecond)
		}
		writeSSE(w, fl, map[string]any{"done": true, "usage": map[string]any{"total_tokens": 0}})
		fmt.Fprint(w, "data: [DONE]\n\n")
		fl.Flush()
		s.metrics.completed.Add(1)
		return
	}

	ag := agent.New(s.client, s.registry, agent.Options{
		System:   s.cfg.system,
		MaxTurns: s.cfg.maxTurns,
		Hooks: agent.Hooks{
			OnText: func(text string) {
				if text != "" {
					writeSSE(w, fl, map[string]any{"delta": text})
				}
			},
			OnToolStart: func(name, args string) {
				s.metrics.toolCalls.Add(1)
			},
		},
	})
	turnCtx, cancel := context.WithTimeout(r.Context(), s.cfg.turnTimeout)
	defer cancel()
	start := time.Now()
	res, err := ag.Run(turnCtx, message)
	if err != nil {
		s.metrics.failed.Add(1)
		if errors.Is(err, context.DeadlineExceeded) {
			err = fmt.Errorf("turn timeout exceeded (%s)", s.cfg.turnTimeout)
		}
		writeSSE(w, fl, map[string]any{"error": err.Error()})
		fmt.Fprint(w, "data: [DONE]\n\n")
		fl.Flush()
		return
	}
	writeSSE(w, fl, map[string]any{
		"done":        true,
		"duration_ms": time.Since(start).Milliseconds(),
		"usage": map[string]any{
			"prompt_tokens":     res.Stats.Prompt,
			"completion_tokens": res.Stats.Completion,
			"total_tokens":      res.Stats.Total,
		},
	})
	fmt.Fprint(w, "data: [DONE]\n\n")
	fl.Flush()
	s.metrics.completed.Add(1)
}

func writeSSE(w io.Writer, fl http.Flusher, payload any) {
	b, _ := json.Marshal(payload)
	fmt.Fprintf(w, "data: %s\n\n", b)
	fl.Flush()
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}
