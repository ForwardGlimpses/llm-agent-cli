package main

import (
	"testing"

	"agentcli/internal/rag"
)

func TestCitedSources(t *testing.T) {
	ans := &rag.Answer{
		Citations: []int{1, 3, 9},
		Contexts: []rag.Context{
			{Index: 1, DocID: "d1", ChunkID: "d1#0", ChunkIndex: 0, Title: "t1", Score: 0.8},
			{Index: 2, DocID: "d2", ChunkID: "d2#1", ChunkIndex: 1, Title: "t2", Score: 0.7},
			{Index: 3, DocID: "d3", ChunkID: "d3#2", ChunkIndex: 2, Title: "t3", Score: 0.6},
		},
	}
	srcs := citedSources(ans)
	if len(srcs) != 2 {
		t.Fatalf("sources = %+v", srcs)
	}
	if srcs[0].DocID != "d1" || srcs[0].ChunkIndex != 0 || srcs[1].DocID != "d3" || srcs[1].ChunkIndex != 2 {
		t.Fatalf("sources = %+v", srcs)
	}
}
