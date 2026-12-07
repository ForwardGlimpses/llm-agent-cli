package kb

import (
	"context"
	"fmt"
	"math"
	"strings"
	"unicode"
)

// HashEmbedder is a deterministic, offline embedding baseline. It hashes
// word tokens and Chinese character n-grams into a fixed-size vector with
// signed hashing, applies sub-linear term frequency, and L2-normalises.
//
// It is intentionally not a neural model: it captures lexical overlap, runs
// anywhere with no API key or model download, and keeps benchmark runs
// reproducible. Use OpenAI text-embedding-3-small or a local bge-m3 server for
// semantic retrieval; the index-tuning methodology is the same.
type HashEmbedder struct {
	Dim       int
	ModelName string
}

// NewHashEmbedder returns a hash embedder. dim defaults to 384.
func NewHashEmbedder(dim int) *HashEmbedder {
	if dim <= 0 {
		dim = 384
	}
	return &HashEmbedder{Dim: dim, ModelName: "local-hash-v2"}
}

func (h *HashEmbedder) Provider() string { return "hash" }
func (h *HashEmbedder) Model() string    { return h.ModelName }
func (h *HashEmbedder) Dimension() int   { return h.Dim }

// Embed implements Embedder.
func (h *HashEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, text := range texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		vec, err := h.embedOne(text)
		if err != nil {
			return nil, fmt.Errorf("embed text %d: %w", i, err)
		}
		out[i] = vec
	}
	return out, nil
}

func (h *HashEmbedder) embedOne(text string) ([]float32, error) {
	features := textFeatures(text)
	if len(features) == 0 {
		return nil, fmt.Errorf("text has no indexable characters")
	}
	vec := make([]float32, h.Dim)
	for key, f := range features {
		// Sub-linear TF: the tenth occurrence matters much less than the first.
		w := featureWeight(f.kind) * (1 + math.Log(f.count))
		sum := featureHash(key)
		idx := int(sum % uint64(h.Dim))
		sign := 1.0
		if sum&(1<<63) != 0 {
			sign = -1
		}
		vec[idx] += float32(sign * w)
	}
	out := Normalize(vec)
	if CheckUnit(out, 1e-4) != nil {
		return nil, fmt.Errorf("embedding collapsed to zero vector")
	}
	return out, nil
}

type featureCount struct {
	kind  byte
	count float64
}

// featureWeight maps a hashed feature to its base weight. Error codes, ticket
// IDs and version strings are the most discriminative tokens in support text,
// so ASCII tokens deliberately outweigh Chinese n-grams.
func featureWeight(kind byte) float64 {
	switch kind {
	case 'w': // ASCII word / code / number
		return 2.5
	case 'b': // CJK bigram
		return 0.8
	case 't': // CJK trigram
		return 0.25
	case 'u': // CJK unigram, mostly function words but useful for rare terms
		return 0.05
	default:
		return 0.5
	}
}

// textFeatures collects weighted features. Keys are prefixed by kind so the
// same bytes in a word and in a Chinese n-gram do not collide.
func textFeatures(text string) map[string]*featureCount {
	features := make(map[string]*featureCount)
	add := func(key string, kind byte) {
		f := features[key]
		if f == nil {
			f = &featureCount{kind: kind}
			features[key] = f
		}
		f.count++
	}

	runes := []rune(strings.ToLower(text))
	var ascii strings.Builder
	var han []rune
	flushASCII := func() {
		if ascii.Len() == 0 {
			return
		}
		add("w:"+ascii.String(), 'w')
		ascii.Reset()
	}
	flushHan := func() {
		if len(han) == 0 {
			return
		}
		// Unigrams help rare single-character terms; bigrams/trigrams carry
		// most of the discriminative signal for Chinese.
		for _, r := range han {
			add("u:"+string(r), 'u')
		}
		for i := 0; i+1 < len(han); i++ {
			add("b:"+string(han[i:i+2]), 'b')
		}
		for i := 0; i+2 < len(han); i++ {
			add("t:"+string(han[i:i+3]), 't')
		}
		han = han[:0]
	}
	for _, r := range runes {
		switch {
		case unicode.Is(unicode.Han, r):
			flushASCII()
			han = append(han, r)
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-' || r == '.' || r == '@':
			flushHan()
			ascii.WriteRune(r)
		default:
			flushASCII()
			flushHan()
		}
	}
	flushASCII()
	flushHan()
	return features
}

// featureHash is FNV-1a over the feature key. Stable across processes and
// machines, unlike map iteration order or runtime hashes.
func featureHash(s string) uint64 {
	const (
		offset = 14695981039346656037
		prime  = 1099511628211
	)
	h := uint64(offset)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= prime
	}
	return h
}
