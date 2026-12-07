package kb

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"agentcli/internal/tools"
)

// SearchTool exposes the knowledge base to the agent loop. It is only
// registered when a DSN is configured, so the default agent stays offline.
func SearchTool(store Retriever, emb Embedder, efSearch int) *tools.Tool {
	return &tools.Tool{
		Name:        "knowledge_search",
		Description: "Search the local pgvector knowledge base for documents relevant to a question. Use it before answering questions about products, policies, incidents or internal documentation.",
		Parameters: tools.ObjectSchema(map[string]any{
			"query": map[string]any{
				"type":        "string",
				"description": "Natural-language search query, in the same language as the question.",
			},
			"top_k": map[string]any{
				"type":        "integer",
				"minimum":     1,
				"maximum":     10,
				"description": "Number of passages to return (default 5).",
			},
			"category": map[string]any{
				"type":        "string",
				"description": "Optional exact metadata filter, e.g. \"API 接入\".",
			},
		}, "query"),
		Handler: func(ctx context.Context, raw json.RawMessage) (string, error) {
			var args struct {
				Query    string `json:"query"`
				TopK     int    `json:"top_k"`
				Category string `json:"category"`
			}
			if err := json.Unmarshal(raw, &args); err != nil {
				return "", fmt.Errorf("invalid arguments: %w", err)
			}
			query := strings.TrimSpace(args.Query)
			if query == "" {
				return "", fmt.Errorf("query is empty")
			}
			if store == nil {
				return "", fmt.Errorf("knowledge base is not configured")
			}
			vectors, err := emb.Embed(ctx, []string{query})
			if err != nil {
				return "", fmt.Errorf("embed query: %w", err)
			}
			if len(vectors) != 1 {
				return "", fmt.Errorf("embedder returned %d vectors for one query", len(vectors))
			}
			var filter map[string]string
			if strings.TrimSpace(args.Category) != "" {
				filter = map[string]string{"category": strings.TrimSpace(args.Category)}
			}
			hits, _, err := store.Retrieve(ctx, query, vectors[0], SearchOptions{
				TopK:          args.TopK,
				Filter:        filter,
				EfSearch:      efSearch,
				IterativeScan: "relaxed_order",
				Mode:          ModeHybridRerank,
				Candidates:    50,
				Rerank:        true,
				Expand:        1,
				DistinctDoc:   true,
			})
			if err != nil {
				return "", err
			}
			out, err := json.Marshal(map[string]any{
				"query":   query,
				"count":   len(hits),
				"results": hits,
			})
			if err != nil {
				return "", err
			}
			return string(out), nil
		},
	}
}
