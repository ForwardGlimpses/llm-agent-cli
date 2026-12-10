package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"agentcli/internal/llm"
)

func TestFakeChatStreamsAndCounts(t *testing.T) {
	s := &server{cfg: config{fake: true}}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat", s.handleChat)
	mux.HandleFunc("/metrics", s.handleMetrics)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	body := strings.NewReader(`{"message":"hello"}`)
	resp, err := http.Post(ts.URL+"/v1/chat", "application/json", body)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var buf bytes.Buffer
	if _, err := buf.ReadFrom(resp.Body); err != nil {
		t.Fatal(err)
	}
	got := buf.String()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, body=%s", resp.StatusCode, got)
	}
	if !strings.Contains(got, `"delta":"这是"`) || !strings.Contains(got, "data: [DONE]") {
		t.Fatalf("stream = %s", got)
	}

	req, _ := http.NewRequest(http.MethodGet, ts.URL+"/metrics", nil)
	mresp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer mresp.Body.Close()
	var metrics bytes.Buffer
	_, _ = metrics.ReadFrom(mresp.Body)
	if !strings.Contains(metrics.String(), "agentsrv_requests_total 1") ||
		!strings.Contains(metrics.String(), "agentsrv_requests_accepted_total 1") ||
		!strings.Contains(metrics.String(), "agentsrv_requests_completed_total 1") {
		t.Fatalf("metrics = %s", metrics.String())
	}
}

func TestConcurrencyLimitReturns429(t *testing.T) {
	s := &server{cfg: config{fake: true}, sem: make(chan struct{}, 1)}
	s.sem <- struct{}{} // occupy the only slot
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat", s.handleChat)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/chat", "application/json", strings.NewReader(`{"message":"hello"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	if got := s.metrics.rejected.Load(); got != 1 {
		t.Fatalf("rejected = %d", got)
	}
	if resp.Header.Get("Retry-After") != "1" {
		t.Fatalf("Retry-After = %q", resp.Header.Get("Retry-After"))
	}
}

func TestHTTPToolWhitelist(t *testing.T) {
	reg, err := buildRegistry()
	if err != nil {
		t.Fatal(err)
	}
	names := reg.Names()
	if len(names) != 2 {
		t.Fatalf("tools = %v", names)
	}
	allowed := map[string]bool{"get_current_time": true, "calculator": true}
	for _, name := range names {
		if !allowed[name] {
			t.Fatalf("unexpected HTTP tool %q", name)
		}
	}
}

func TestTurnTimeout(t *testing.T) {
	hang := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Simulate a slow upstream. Keep this bounded so httptest.Server.Close
		// cannot hang the test if the transport holds the connection open.
		time.Sleep(500 * time.Millisecond)
	}))
	defer hang.Close()

	client := llm.New(llm.Config{
		BaseURL:        hang.URL + "/v1",
		APIKey:         "test",
		Model:          "test",
		RequestTimeout: 5 * time.Second,
	})
	reg, err := buildRegistry()
	if err != nil {
		t.Fatal(err)
	}
	s := &server{cfg: config{turnTimeout: 100 * time.Millisecond}, client: client, registry: reg}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat", s.handleChat)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	start := time.Now()
	resp, err := http.Post(ts.URL+"/v1/chat", "application/json", strings.NewReader(`{"message":"hello"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var buf bytes.Buffer
	_, _ = buf.ReadFrom(resp.Body)
	if time.Since(start) > 2*time.Second {
		t.Fatalf("timeout took too long: %s", time.Since(start))
	}
	if !strings.Contains(buf.String(), "turn timeout") {
		t.Fatalf("body = %s", buf.String())
	}
}
