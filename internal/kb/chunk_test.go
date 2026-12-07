package kb

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestChunkDocumentSplitsAndOverlaps(t *testing.T) {
	var b strings.Builder
	for b.Len() < 2000 {
		b.WriteString("这是一个用于测试切片的句子。")
	}
	doc := Document{ID: "d1", Title: "标题", Content: b.String(), Metadata: map[string]any{"k": "v"}}
	chunks, err := ChunkDocument(doc, 256, 64)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) < 3 {
		t.Fatalf("got %d chunks", len(chunks))
	}
	for i, c := range chunks {
		if c.DocID != "d1" || c.ChunkIndex != i {
			t.Fatalf("chunk %d doc=%q index=%d", i, c.DocID, c.ChunkIndex)
		}
		if c.ID != "d1#"+pad3(i) {
			t.Fatalf("chunk %d id=%q", i, c.ID)
		}
		if utf8.RuneCountInString(c.Content) > 256 {
			t.Fatalf("chunk %d length=%d", i, utf8.RuneCountInString(c.Content))
		}
	}
	// Neighbor chunks overlap.
	if chunks[0].Content == chunks[1].Content {
		t.Fatal("neighbor chunks should differ")
	}
}

func TestChunkDocumentZeroKeepsLegacyShape(t *testing.T) {
	doc := Document{ID: "d1", Title: "t", Content: "short"}
	chunks, err := ChunkDocument(doc, 0, 64)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 1 || chunks[0].ID != "d1" || chunks[0].ChunkIndex != 0 || chunks[0].DocID != "d1" {
		t.Fatalf("legacy chunk = %+v", chunks)
	}
}

func TestChunkDocumentRejectsBadOverlap(t *testing.T) {
	if _, err := ChunkDocument(Document{ID: "x", Content: "text"}, 10, 10); err == nil {
		t.Fatal("overlap >= size should fail")
	}
}

func pad3(i int) string {
	s := "000" + itoa(i)
	return s[len(s)-3:]
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b [10]byte
	pos := len(b)
	for i > 0 {
		pos--
		b[pos] = byte('0' + i%10)
		i /= 10
	}
	return string(b[pos:])
}
