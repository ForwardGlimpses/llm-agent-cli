// Command loadgen drives /v1/chat with a fixed number of requests at a fixed
// concurrency and prints QPS plus latency percentiles. It is deliberately
// simple: no retries, no think time, so 429s are visible instead of hidden.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

type result struct {
	status   int
	duration time.Duration
	err      error
	done     bool
}

func main() {
	url := flag.String("url", "http://127.0.0.1:8080/v1/chat", "chat endpoint")
	n := flag.Int("n", 2000, "number of requests")
	c := flag.Int("c", 50, "concurrency")
	message := flag.String("message", "你好，介绍一下你自己", "user message")
	timeout := flag.Duration("timeout", 30*time.Second, "per-request timeout")
	flag.Parse()
	if *n <= 0 || *c <= 0 {
		fmt.Fprintln(os.Stderr, "-n and -c must be positive")
		os.Exit(2)
	}
	if *c > *n {
		*c = *n
	}

	transport := &http.Transport{
		MaxIdleConns:        *c * 2,
		MaxIdleConnsPerHost: *c,
		MaxConnsPerHost:     *c,
		IdleConnTimeout:     30 * time.Second,
	}
	client := &http.Client{Transport: transport, Timeout: *timeout}
	body, _ := json.Marshal(map[string]string{"message": *message})

	var ok, tooMany, failed, other, doneCount atomic.Int64
	var mu sync.Mutex
	latencies := make([]time.Duration, 0, *n)
	jobs := make(chan struct{})
	var wg sync.WaitGroup

	start := time.Now()
	for i := 0; i < *c; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range jobs {
				r := one(client, *url, body)
				switch {
				case r.err != nil:
					failed.Add(1)
				case r.status == http.StatusOK:
					ok.Add(1)
					if r.done {
						doneCount.Add(1)
					}
					mu.Lock()
					latencies = append(latencies, r.duration)
					mu.Unlock()
				case r.status == http.StatusTooManyRequests:
					tooMany.Add(1)
				default:
					other.Add(1)
				}
			}
		}()
	}
	for i := 0; i < *n; i++ {
		jobs <- struct{}{}
	}
	close(jobs)
	wg.Wait()
	elapsed := time.Since(start)

	sort.Slice(latencies, func(i, j int) bool { return latencies[i] < latencies[j] })
	fmt.Printf("requests=%d concurrency=%d elapsed=%s qps=%.1f success_qps=%.1f\n", *n, *c, elapsed.Round(time.Millisecond), float64(*n)/elapsed.Seconds(), float64(ok.Load())/elapsed.Seconds())
	fmt.Printf("status: 200=%d 429=%d errors=%d other=%d done=%d\n", ok.Load(), tooMany.Load(), failed.Load(), other.Load(), doneCount.Load())
	if len(latencies) > 0 {
		fmt.Printf("latency(200): p50=%s p95=%s p99=%s max=%s\n",
			pct(latencies, 50).Round(time.Millisecond),
			pct(latencies, 95).Round(time.Millisecond),
			pct(latencies, 99).Round(time.Millisecond),
			latencies[len(latencies)-1].Round(time.Millisecond))
	}
	if tooMany.Load() > 0 {
		fmt.Printf("429_ratio=%.2f%%\n", float64(tooMany.Load())/float64(*n)*100)
	}
}

func one(client *http.Client, url string, body []byte) result {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return result{err: err}
	}
	req.Header.Set("Content-Type", "application/json")
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return result{err: err, duration: time.Since(start)}
	}
	defer resp.Body.Close()
	payload, readErr := io.ReadAll(resp.Body)
	if readErr != nil {
		return result{status: resp.StatusCode, err: readErr, duration: time.Since(start)}
	}
	return result{
		status:   resp.StatusCode,
		duration: time.Since(start),
		done:     bytes.Contains(payload, []byte("[DONE]")),
	}
}

func pct(sorted []time.Duration, p int) time.Duration {
	if len(sorted) == 0 {
		return 0
	}
	idx := (p*len(sorted))/100 - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}
