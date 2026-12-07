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

func TestChunkDocumentEmptyContent(t *testing.T) {
	chunks, err := ChunkDocument(Document{ID: "d1", Title: "t"}, 128, 16)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 1 || chunks[0].ID != "d1#000" || chunks[0].ChunkIndex != 0 {
		t.Fatalf("empty chunks = %+v", chunks)
	}
}

func TestChunkDocumentLongWithoutPunctuation(t *testing.T) {
	doc := Document{ID: "d1", Content: strings.Repeat("x", 1000)}
	chunks, err := ChunkDocument(doc, 128, 16)
	if err != nil {
		t.Fatal(err)
	}
	if len(chunks) < 5 {
		t.Fatalf("got %d chunks", len(chunks))
	}
	for i, c := range chunks {
		if utf8.RuneCountInString(c.Content) > 128 {
			t.Fatalf("chunk %d too long: %d", i, utf8.RuneCountInString(c.Content))
		}
	}
}

func TestChunkDocumentPrefersBoundary(t *testing.T) {
	content := strings.Repeat("甲", 90) + "。" + strings.Repeat("乙", 200)
	chunks, err := ChunkDocument(Document{ID: "d1", Content: content}, 100, 10)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(chunks[0].Content, "。") {
		t.Fatalf("first chunk does not end on boundary: %q", chunks[0].Content)
	}
}

func TestChunkDocumentDeterministic(t *testing.T) {
	doc := Document{ID: "d1", Content: strings.Repeat("测试句子。", 100)}
	a, err := ChunkDocument(doc, 128, 32)
	if err != nil {
		t.Fatal(err)
	}
	b, err := ChunkDocument(doc, 128, 32)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != len(b) {
		t.Fatalf("chunk count differs: %d vs %d", len(a), len(b))
	}
	for i := range a {
		if a[i].ID != b[i].ID || a[i].Content != b[i].Content || a[i].ChunkIndex != b[i].ChunkIndex {
			t.Fatalf("chunk %d differs", i)
		}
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
