package kb

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func TestOpenAIEmbedderBatchesOrdersAndAuthenticates(t *testing.T) {
	var (
		mu       sync.Mutex
		requests []embedRequest
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Errorf("Authorization = %q", got)
		}
		var req embedRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		mu.Lock()
		requests = append(requests, req)
		mu.Unlock()
		// Return the vectors out of order to verify the index-based sort.
		data := make([]map[string]any, 0, len(req.Input))
		for i := len(req.Input) - 1; i >= 0; i-- {
			vec := make([]float32, req.Dimensions)
			// Encode the text identity, not the batch-local position: "a"
			// must always come back as 1 even when it shares a later batch.
			for j := range vec {
				vec[j] = float32(req.Input[i][0] - 'a' + 1)
			}
			data = append(data, map[string]any{"index": i, "embedding": vec})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
	}))
	defer srv.Close()

	emb, err := NewEmbedder(EmbedConfig{
		Provider: "openai", BaseURL: srv.URL, APIKey: "test-key",
		Model: "text-embedding-3-small", Dim: 4, BatchSize: 2, HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	vecs, err := emb.Embed(context.Background(), []string{"a", "b", "c"})
	if err != nil {
		t.Fatal(err)
	}
	if len(vecs) != 3 {
		t.Fatalf("got %d vectors", len(vecs))
	}
	for i, v := range vecs {
		if len(v) != 4 {
			t.Fatalf("vector %d has %d dims", i, len(v))
		}
		if v[0] != float32(i+1) {
			t.Fatalf("vector %d first element = %v, want %d (index sort failed)", i, v[0], i+1)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if len(requests) != 2 {
		t.Fatalf("got %d HTTP requests, want 2", len(requests))
	}
	if requests[0].Model != "text-embedding-3-small" || requests[0].Dimensions != 4 || requests[0].EncodingFormat != "float" {
		t.Fatalf("unexpected request: %+v", requests[0])
	}
	if len(requests[0].Input) != 2 || len(requests[1].Input) != 1 {
		t.Fatalf("batch sizes = %d, %d", len(requests[0].Input), len(requests[1].Input))
	}
}

func TestOpenAIEmbedderRejectsDimensionMismatch(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []map[string]any{{"index": 0, "embedding": []float32{1, 2}}},
		})
	}))
	defer srv.Close()
	emb, err := NewEmbedder(EmbedConfig{
		Provider: "openai", BaseURL: srv.URL, Model: "m", Dim: 4, BatchSize: 1, HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := emb.Embed(context.Background(), []string{"a"}); err == nil || !strings.Contains(err.Error(), "dimension") {
		t.Fatalf("err = %v, want dimension mismatch", err)
	}
}

func TestNewEmbedderRejectsHugeDimension(t *testing.T) {
	if _, err := NewEmbedder(EmbedConfig{Provider: "hash", Dim: 5000}); err == nil {
		t.Fatal("dimension above the pgvector index limit should fail")
	}
}

func TestOllamaOmitsDimensionsParam(t *testing.T) {
	var got embedRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&got)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []map[string]any{{"index": 0, "embedding": []float32{1, 0, 0, 0}}},
		})
	}))
	defer srv.Close()
	emb, err := NewEmbedder(EmbedConfig{
		Provider: "ollama", BaseURL: srv.URL, Model: "bge-m3", Dim: 4, BatchSize: 1, HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := emb.Embed(context.Background(), []string{"a"}); err != nil {
		t.Fatal(err)
	}
	if got.Dimensions != 0 {
		t.Fatalf("Ollama request sent dimensions=%d, want 0 (omitted)", got.Dimensions)
	}
	if got.Model != "bge-m3" {
		t.Fatalf("model = %q", got.Model)
	}
}

func TestOpenAIEmbedderSurfacesAPIError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, `{"error":{"message":"bad model"}}`)
	}))
	defer srv.Close()
	emb, err := NewEmbedder(EmbedConfig{
		Provider: "openai", BaseURL: srv.URL, Model: "nope", Dim: 4, BatchSize: 1, HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = emb.Embed(context.Background(), []string{"a"})
	if err == nil || !strings.Contains(err.Error(), "400") {
		t.Fatalf("err = %v, want HTTP 400", err)
	}
}
