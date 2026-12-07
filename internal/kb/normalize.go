package kb

import (
	"fmt"
	"math"
)

// Normalize returns an L2-normalised copy of v. A zero (or non-finite) vector
// is returned unchanged; callers should reject it rather than store it.
func Normalize(v []float32) []float32 {
	out := make([]float32, len(v))
	copy(out, v)
	norm := Norm(out)
	if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
		return out
	}
	inv := float32(1 / norm)
	for i := range out {
		out[i] *= inv
	}
	return out
}

// Norm returns the Euclidean length of v, accumulated in float64 to avoid
// overflow when an embedding model emits large values.
func Norm(v []float32) float64 {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	return math.Sqrt(sum)
}

// Cosine returns the cosine similarity of a and b. It does not normalise, so
// callers must pass unit vectors (the store always stores normalised vectors).
func Cosine(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("vector length mismatch: %d vs %d", len(a), len(b))
	}
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0, fmt.Errorf("cosine of a zero vector is undefined")
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb)), nil
}

// L2 returns the Euclidean distance between a and b.
func L2(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("vector length mismatch: %d vs %d", len(a), len(b))
	}
	var sum float64
	for i := range a {
		d := float64(a[i]) - float64(b[i])
		sum += d * d
	}
	return math.Sqrt(sum), nil
}

// CheckUnit returns an error when v is not approximately unit length. It is
// used by ingestion to catch a broken embedder early.
func CheckUnit(v []float32, tolerance float64) error {
	if len(v) == 0 {
		return fmt.Errorf("empty vector")
	}
	n := Norm(v)
	if math.IsNaN(n) || math.IsInf(n, 0) {
		return fmt.Errorf("vector contains NaN or Inf")
	}
	if math.Abs(n-1) > tolerance {
		return fmt.Errorf("vector is not unit length: norm=%.6f (tolerance %.3f)", n, tolerance)
	}
	return nil
}
