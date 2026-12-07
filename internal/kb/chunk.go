package kb

import (
	"fmt"
	"strings"
)

// ChunkDocument splits a document into overlapping chunks.
//
// size and overlap are measured in runes (the natural unit for Chinese text),
// not bytes. When size <= 0 the document is kept whole: DocID=ID,
// ChunkIndex=0, which is the v0.2 behaviour selected by `--chunk 0`.
func ChunkDocument(doc Document, size, overlap int) ([]Document, error) {
	if size < 0 {
		return nil, fmt.Errorf("chunk size must be >= 0")
	}
	if size == 0 {
		d := doc
		if strings.TrimSpace(d.DocID) == "" {
			d.DocID = doc.ID
		}
		d.ChunkIndex = 0
		return []Document{d}, nil
	}
	if overlap < 0 {
		return nil, fmt.Errorf("chunk overlap must be >= 0")
	}
	if overlap >= size {
		return nil, fmt.Errorf("chunk overlap (%d) must be smaller than chunk size (%d)", overlap, size)
	}
	runes := []rune(doc.Content)
	if len(runes) == 0 {
		d := doc
		d.DocID = doc.ID
		d.ChunkIndex = 0
		d.ID = doc.ID + "#000"
		return []Document{d}, nil
	}
	docID := doc.ID
	if strings.TrimSpace(doc.DocID) != "" {
		docID = doc.DocID
	}
	var chunks []Document
	for start := 0; start < len(runes); {
		end := start + size
		if end > len(runes) {
			end = len(runes)
		}
		// Prefer a sentence/paragraph boundary in the second half of the
		// window; hard-cut only when there is no reasonable boundary.
		if end < len(runes) {
			minBoundary := start + size/2
			for i := end - 1; i >= minBoundary; i-- {
				if isChunkBoundary(runes[i]) {
					end = i + 1
					break
				}
			}
		}
		text := strings.TrimSpace(string(runes[start:end]))
		if text != "" {
			d := doc
			d.ID = fmt.Sprintf("%s#%03d", doc.ID, len(chunks))
			d.DocID = docID
			d.ChunkIndex = len(chunks)
			d.Content = text
			d.Embedding = nil
			chunks = append(chunks, d)
		}
		if end >= len(runes) {
			break
		}
		next := end - overlap
		if next <= start {
			next = end
		}
		start = next
	}
	if len(chunks) == 0 {
		return nil, fmt.Errorf("document %s produced no chunks", doc.ID)
	}
	return chunks, nil
}

func isChunkBoundary(r rune) bool {
	switch r {
	case '\n', '。', '！', '？', '；', '.', '!', '?', ';':
		return true
	default:
		return false
	}
}

// ChunkDocuments expands every document with ChunkDocument and assigns
// deterministic chunk IDs.
func ChunkDocuments(docs []Document, size, overlap int) ([]Document, error) {
	if size <= 0 {
		out := make([]Document, len(docs))
		for i, d := range docs {
			chunks, err := ChunkDocument(d, 0, 0)
			if err != nil {
				return nil, err
			}
			out[i] = chunks[0]
		}
		return out, nil
	}
	var out []Document
	for _, d := range docs {
		chunks, err := ChunkDocument(d, size, overlap)
		if err != nil {
			return nil, err
		}
		out = append(out, chunks...)
	}
	return out, nil
}
