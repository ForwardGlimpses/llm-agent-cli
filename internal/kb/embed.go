package kb

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"
)

// EmbedConfig selects and configures an embedding provider.
type EmbedConfig struct {
	Provider string // hash | openai | ollama
	BaseURL  string
	APIKey   string
	Model    string
	// Dim is the requested vector size. 0 means the provider default.
	Dim int
	// BatchSize is the number of texts per HTTP request (default 64).
	BatchSize int
	// HTTPClient is optional; tests inject httptest's client.
	HTTPClient *http.Client
}

// NewEmbedder builds an Embedder from config.
func NewEmbedder(cfg EmbedConfig) (Embedder, error) {
	provider := strings.ToLower(strings.TrimSpace(cfg.Provider))
	if provider == "" {
		provider = "hash"
	}
	if cfg.Dim < 0 || cfg.Dim > 2000 {
		return nil, fmt.Errorf("embedding dimension must be between 0 and 2000, got %d (pgvector index limit)", cfg.Dim)
	}
	switch provider {
	case "hash":
		return NewHashEmbedder(cfg.Dim), nil
	case "openai":
		if cfg.Model == "" {
			cfg.Model = "text-embedding-3-small"
		}
		if cfg.Dim == 0 {
			cfg.Dim = 1536
		}
		if cfg.BaseURL == "" {
			cfg.BaseURL = "https://api.openai.com/v1"
		}
		return newOpenAIEmbedder("openai", cfg)
	case "ollama", "bge-m3", "bgem3":
		if cfg.Model == "" {
			cfg.Model = "bge-m3"
		}
		if cfg.Dim == 0 {
			cfg.Dim = 1024
		}
		if cfg.BaseURL == "" {
			cfg.BaseURL = "http://127.0.0.1:11434/v1"
		}
		return newOpenAIEmbedder("ollama", cfg)
	default:
		return nil, fmt.Errorf("unknown embedding provider %q (want hash, openai or ollama)", cfg.Provider)
	}
}

type openAIEmbedder struct {
	provider  string
	baseURL   string
	apiKey    string
	model     string
	dim       int
	batchSize int
	client    *http.Client
}

func newOpenAIEmbedder(provider string, cfg EmbedConfig) (*openAIEmbedder, error) {
	if cfg.Dim <= 0 {
		return nil, fmt.Errorf("embedding dimension must be positive")
	}
	batch := cfg.BatchSize
	if batch <= 0 {
		batch = 64
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 120 * time.Second}
	}
	return &openAIEmbedder{
		provider:  provider,
		baseURL:   strings.TrimRight(cfg.BaseURL, "/"),
		apiKey:    cfg.APIKey,
		model:     cfg.Model,
		dim:       cfg.Dim,
		batchSize: batch,
		client:    client,
	}, nil
}

func (e *openAIEmbedder) Provider() string { return e.provider }
func (e *openAIEmbedder) Model() string    { return e.model }
func (e *openAIEmbedder) Dimension() int   { return e.dim }

// dimensionsParam omits the OpenAI-specific `dimensions` field for Ollama,
// whose OpenAI-compatible endpoint does not implement it. The returned vector
// length is still validated against Dimension().
func (e *openAIEmbedder) dimensionsParam() int {
	if e.provider == "ollama" {
		return 0
	}
	return e.dim
}

type embedRequest struct {
	Model          string   `json:"model"`
	Input          []string `json:"input"`
	Dimensions     int      `json:"dimensions,omitempty"`
	EncodingFormat string   `json:"encoding_format,omitempty"`
}

type embedResponse struct {
	Data []struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
		TotalTokens  int `json:"total_tokens"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
}

// Embed implements Embedder by batching the inputs.
func (e *openAIEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, 0, len(texts))
	for start := 0; start < len(texts); start += e.batchSize {
		end := start + e.batchSize
		if end > len(texts) {
			end = len(texts)
		}
		batch, err := e.embedBatch(ctx, texts[start:end])
		if err != nil {
			return nil, fmt.Errorf("embed batch [%d:%d]: %w", start, end, err)
		}
		out = append(out, batch...)
	}
	return out, nil
}

func (e *openAIEmbedder) embedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	body, err := json.Marshal(embedRequest{
		Model:          e.model,
		Input:          texts,
		Dimensions:     e.dimensionsParam(),
		EncodingFormat: "float",
	})
	if err != nil {
		return nil, err
	}
	url := e.baseURL + "/embeddings"

	var lastErr error
	for attempt := 0; attempt < 4; attempt++ {
		if attempt > 0 {
			delay := time.Duration(500*(1<<(attempt-1))) * time.Millisecond
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(delay):
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		if e.apiKey != "" {
			req.Header.Set("Authorization", "Bearer "+e.apiKey)
		}
		resp, err := e.client.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		data, readErr := io.ReadAll(io.LimitReader(resp.Body, 32<<20))
		resp.Body.Close()
		if readErr != nil {
			lastErr = readErr
			continue
		}
		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 {
			lastErr = fmt.Errorf("embedding API returned %s: %s", resp.Status, snippet(data))
			if retryAfter := parseRetryAfter(resp.Header.Get("Retry-After")); retryAfter > 0 {
				select {
				case <-ctx.Done():
					return nil, ctx.Err()
				case <-time.After(retryAfter):
				}
			}
			continue
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil, fmt.Errorf("embedding API returned %s: %s", resp.Status, snippet(data))
		}
		var parsed embedResponse
		if err := json.Unmarshal(data, &parsed); err != nil {
			return nil, fmt.Errorf("decode embedding response: %w", err)
		}
		if parsed.Error != nil {
			return nil, fmt.Errorf("embedding API error: %s", parsed.Error.Message)
		}
		if len(parsed.Data) != len(texts) {
			return nil, fmt.Errorf("embedding API returned %d vectors for %d inputs", len(parsed.Data), len(texts))
		}
		sort.Slice(parsed.Data, func(i, j int) bool { return parsed.Data[i].Index < parsed.Data[j].Index })
		out := make([][]float32, len(texts))
		for i, item := range parsed.Data {
			if item.Index != i {
				return nil, fmt.Errorf("embedding API returned index %d at position %d", item.Index, i)
			}
			if len(item.Embedding) != e.dim {
				return nil, fmt.Errorf("embedding %d has dimension %d, want %d (check --dim / model)", i, len(item.Embedding), e.dim)
			}
			out[i] = item.Embedding
		}
		return out, nil
	}
	if lastErr == nil {
		lastErr = fmt.Errorf("embedding request failed")
	}
	return nil, lastErr
}

func snippet(b []byte) string {
	s := strings.TrimSpace(string(b))
	if len(s) > 500 {
		s = s[:500] + "..."
	}
	return s
}

func parseRetryAfter(v string) time.Duration {
	if v == "" {
		return 0
	}
	if secs, err := time.ParseDuration(v + "s"); err == nil {
		if secs > 0 && secs <= time.Minute {
			return secs
		}
	}
	if t, err := http.ParseTime(v); err == nil {
		d := time.Until(t)
		if d > 0 && d <= time.Minute {
			return d
		}
	}
	return 0
}
