package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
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
